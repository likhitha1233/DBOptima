"""Shared pytest fixtures.

Environment is set before the app is imported so the test database, API key
and model folder stay inside a temporary directory. The database is SQLite
and no external network is used.
"""

import math
import os
import random
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_TMP = tempfile.mkdtemp(prefix="dboptima_tests_")
os.environ["DB_NAME"] = os.path.join(_TMP, "test.db")
os.environ["API_KEYS"] = "test-key-123"
os.environ["DISABLE_AUTH"] = "false"
os.environ["DISABLE_RATE_LIMIT"] = "true"
os.environ["TRUST_PROXY_HEADERS"] = "false"
os.environ["MODELS_DIR"] = os.path.join(_TMP, "models")
os.environ["ENABLE_BACKGROUND_COLLECTION"] = "false"
os.environ["CORS_ORIGINS"] = "http://localhost:8501"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core import database  # noqa: E402
from app.main import app  # noqa: E402
from app.models import DatabaseMetrics, QueryLog  # noqa: E402

TEST_KEY = "test-key-123"

QUERY_TEXTS = [
    "SELECT * FROM orders WHERE orders.customer_id = 1042 ORDER BY orders.created_at DESC",
    "SELECT * FROM products WHERE products.category_id = 7 ORDER BY products.price",
    "SELECT * FROM users WHERE users.email = 'demo@example.com'",
]


def seed_database():
    """Create the schema and insert small SYNTHETIC data sets."""
    database.initialize_database()
    database.create_tables()
    rng = random.Random(0)
    now = datetime.now().replace(microsecond=0)
    with database.SessionLocal() as db:
        if db.query(DatabaseMetrics).count() > 0:
            return
        for i in range(300):
            t = now - timedelta(minutes=10 * (300 - i))
            hour = t.hour + t.minute / 60.0
            daily = math.sin(2 * math.pi * (hour - 9) / 24)
            db.add(DatabaseMetrics(
                timestamp=t,
                cpu_usage=40 + 18 * daily + rng.gauss(0, 1.5),
                memory_usage=52 + 6 * daily + rng.gauss(0, 1.0),
                disk_usage=40 + 0.05 * i + rng.gauss(0, 0.2),
                connections=int(70 + 20 * daily + rng.gauss(0, 3)),
                queries_per_second=220 + 90 * daily + rng.gauss(0, 10),
                slow_queries=max(0, int(3 + 5 * max(0.0, daily) + rng.gauss(0, 1))),
            ))
        for i in range(30):
            slow = i % 2 == 0
            db.add(QueryLog(
                timestamp=now - timedelta(minutes=20 * i),
                query_text=QUERY_TEXTS[i % len(QUERY_TEXTS)],
                execution_time=1500.0 if slow else 80.0,
                rows_examined=20000 if slow else 4000,
                rows_returned=50,
                database_name="demo",
                user="demo_user",
                host="test-host",
                is_slow=slow,
            ))
        db.commit()


seed_database()


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def auth_headers():
    return {"Authorization": f"Bearer {TEST_KEY}"}
