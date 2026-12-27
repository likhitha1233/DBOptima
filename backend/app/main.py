"""FastAPI entry point for DBOptima.

Run from the repository root:  uvicorn app.main:app --reload
Importing this module has no side effects. The database is initialized and the
optional background collector starts inside the FastAPI lifespan.
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

from dotenv import load_dotenv
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import public_router, router
from app.core.config import settings
from app.core.database import (
    create_tables,
    health_check as db_health_check,
    initialize_database,
)
from app.core.scheduler import background_collector
from app.core.security import add_security_headers, security_check
from app.ml.anomaly_detector import anomaly_detector
from app.ml.enhanced_predictor import enhanced_predictor

load_dotenv()
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

APP_VERSION = "2.0.0"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the database and optional background tasks on startup."""
    initialize_database()
    create_tables()
    try:
        if anomaly_detector.load_historical_data(hours_back=24):
            anomaly_detector.train_models()
    except Exception as exc:  # pragma: no cover - depends on stored data
        logger.warning("Anomaly detector initialization skipped: %s", exc)
    try:
        enhanced_predictor.ensure_initialized()
    except Exception as exc:  # pragma: no cover - depends on stored data
        logger.warning("Predictor initialization skipped: %s", exc)
    if os.getenv("ENABLE_BACKGROUND_COLLECTION", "false").lower() == "true":
        background_collector.collection_interval = int(
            os.getenv("COLLECTION_INTERVAL", "10")
        )
        background_collector.start()
        logger.info("Background data collection started")
    try:
        yield
    finally:
        if background_collector.is_running:
            background_collector.stop()


app = FastAPI(
    title="DBOptima - AI Database Performance Optimizer",
    description=(
        "Database performance monitoring with SQLite by default. "
        "Demo data is synthetic unless you seed real metrics."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_methods,
    allow_headers=settings.cors_headers,
)
app.middleware("http")(add_security_headers)


@app.middleware("http")
async def log_requests(request, call_next):
    """Trace each request with one request ID and a response time header."""
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    request.state.request_id = request_id
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Request failed: %s %s", request.method, request.url.path)
        raise
    elapsed = time.perf_counter() - start
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Response-Time"] = f"{elapsed:.3f}"
    logger.info(
        "%s %s -> %s (%.3fs) [%s]",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
        request_id,
    )
    return response


app.include_router(public_router, prefix="/api/v1")
app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    """Public root endpoint with API locations."""
    return {
        "name": "DBOptima - AI Database Performance Optimizer",
        "version": APP_VERSION,
        "docs": "/docs",
        "health": "/health",
        "api_base": "/api/v1",
        "auth": "Send 'Authorization: Bearer <API key>' on protected routes",
    }


@app.get("/ping")
async def ping():
    """Public liveness check (no API key needed)."""
    return {"status": "ok", "message": "pong", "timestamp": datetime.now().isoformat()}


@app.get("/health")
async def health():
    """Public health check (no API key needed)."""
    db = db_health_check()
    return {
        "status": "ok" if db.get("status") == "healthy" else "degraded",
        "database": db,
        "version": APP_VERSION,
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/info")
async def info(security_info: dict = Depends(security_check)):
    """Protected build and configuration summary."""
    return {
        "name": "DBOptima - AI Database Performance Optimizer",
        "version": APP_VERSION,
        "environment": os.getenv("ENVIRONMENT", "development"),
        "python_version": (
            f"{os.sys.version_info.major}.{os.sys.version_info.minor}."
            f"{os.sys.version_info.micro}"
        ),
        "config": {
            "db_type": settings.db_type,
            "monitoring_interval": settings.monitoring_interval,
            "slow_query_threshold": settings.slow_query_threshold,
            "auth_disabled": settings.disable_auth,
            "rate_limit_disabled": settings.disable_rate_limit,
            "trust_proxy_headers": settings.trust_proxy_headers,
            "cors_origins": settings.cors_origins,
            "background_collection": background_collector.is_running,
        },
        "client": security_info.get("api_key_name", "anonymous"),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/system/status")
async def system_status(security_info: dict = Depends(security_check)):
    """Protected system status summary."""
    model_info = enhanced_predictor.get_model_info()
    anomaly_summary = anomaly_detector.get_anomaly_summary()
    return {
        "status": "healthy",
        "version": APP_VERSION,
        "timestamp": datetime.now().isoformat(),
        "components": {
            "database": db_health_check(),
            "ml_system": {
                "models_trained": sum(
                    1 for item in model_info.values() if item.get("status") != "not_trained"
                ),
                "total_models": len(model_info),
                "anomaly_models_trained": sum(
                    anomaly_summary.get("model_status", {}).values()
                ),
            },
            "background_collector": background_collector.get_status(),
            "api": {"status": "running"},
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )
