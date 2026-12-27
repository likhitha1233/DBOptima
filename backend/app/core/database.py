"""SQLite-first database helpers.

SQLite is the default and the only path tested by this project. PostgreSQL and
MySQL URLs are still built from environment variables, but they are not tested
against real servers. Initialization happens in ``initialize_database()``,
called from the FastAPI lifespan, so importing this module touches no file or
database.
"""

import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

from .config import settings
from .exceptions import DatabaseConnectionError, DatabaseQueryError

logger = logging.getLogger(__name__)

Base = declarative_base()
engine = None
_session_factory = None


class _SessionLocalProxy:
    """Stable callable that forwards to the current session factory.

    Modules may import ``SessionLocal`` before ``initialize_database()`` runs
    (for example during application import). This proxy looks up the factory
    at call time, so the imported name never becomes stale.
    """

    def __call__(self, *args, **kwargs):
        if _session_factory is None:
            raise DatabaseConnectionError(
                "Database not initialized. Call initialize_database() first."
            )
        return _session_factory(*args, **kwargs)


SessionLocal = _SessionLocalProxy()

IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_valid_identifier(name: str) -> bool:
    """True when name is a safe SQL identifier (letters, digits, underscore)."""
    return isinstance(name, str) and bool(IDENTIFIER_RE.match(name))


def validate_identifier(name: str) -> str:
    """Return name if it is a safe identifier, else raise ValueError."""
    if not is_valid_identifier(name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def get_valid_table_names() -> List[str]:
    """List tables in the connected database (empty when not initialized)."""
    if engine is None:
        return []
    return list(inspect(engine).get_table_names())


def get_table_schema(table_name: str) -> Dict[str, Any]:
    """Return column metadata for a table after validating its name."""
    validate_identifier(table_name)
    if engine is None:
        raise DatabaseConnectionError("Database not initialized")
    inspector = inspect(engine)
    if table_name not in inspector.get_table_names():
        raise ValueError(f"Unknown table: {table_name}")
    return {
        "table": table_name,
        "columns": [
            {
                "name": column["name"],
                "type": str(column["type"]),
                "nullable": column.get("nullable", True),
            }
            for column in inspector.get_columns(table_name)
        ],
    }


def initialize_database(database_url: Optional[str] = None) -> None:
    """Create the engine, session factory and tables. Safe to call repeatedly."""
    global engine, _session_factory
    from .. import models  # noqa: F401  registers the ORM models on Base

    url = database_url or settings.database_url
    kwargs: Dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        else:
            path = url.replace("sqlite:///", "", 1)
            parent = Path(path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url, **kwargs)
    _session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    create_tables()
    logger.info("Database initialized (%s)", url.split("://", 1)[0])


def create_tables() -> None:
    if engine is None:
        raise DatabaseConnectionError("Database not initialized")
    Base.metadata.create_all(bind=engine)


def drop_tables() -> None:
    if engine is None:
        raise DatabaseConnectionError("Database not initialized")
    Base.metadata.drop_all(bind=engine)


def get_db() -> Iterator[Any]:
    """FastAPI dependency that yields a request-scoped session."""
    if _session_factory is None:
        raise DatabaseConnectionError("Database not initialized")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_session() -> Iterator[Any]:
    if _session_factory is None:
        raise DatabaseConnectionError("Database not initialized")
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def test_connection() -> bool:
    """Return True when a simple SELECT succeeds."""
    if engine is None:
        return False
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError as exc:
        logger.warning("Database connection test failed: %s", exc)
        return False


def health_check() -> Dict[str, Any]:
    """Health summary used by /health and the router health endpoint."""
    if test_connection():
        return {"status": "healthy", "message": "Database connection OK", "type": settings.db_type}
    return {"status": "unhealthy", "message": "Database not reachable", "type": settings.db_type}


def execute_query_with_retry(
    query: str, params: Optional[Dict[str, Any]] = None, max_attempts: int = 3
) -> Any:
    """Run a parameterized query with simple retries."""
    if engine is None:
        raise DatabaseConnectionError("Database not initialized")
    last_error: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            with engine.connect() as connection:
                result = connection.execute(text(query), params or {})
                if result.returns_rows:
                    return result.fetchall()
                connection.commit()
                return result.rowcount
        except SQLAlchemyError as exc:
            last_error = exc
            logger.warning("Query attempt %d failed: %s", attempt + 1, exc)
    raise DatabaseQueryError(f"Query failed after {max_attempts} attempts: {last_error}")


def get_database_info() -> Dict[str, Any]:
    """Describe the configured database without exposing credentials."""
    url = settings.database_url
    return {
        "status": "connected" if test_connection() else "disconnected",
        "type": settings.db_type,
        "name": settings.db_name,
        "url_scheme": url.split("://", 1)[0],
    }
