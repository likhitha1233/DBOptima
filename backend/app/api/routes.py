from datetime import datetime, timedelta
import logging
import uuid
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import text, inspect as sa_inspect
from app.core import database
from typing import Dict, Optional, Any
from concurrent.futures import ThreadPoolExecutor
from app.core.database import get_db, SessionLocal
from app.core.security import security_check
from app.monitoring.db_monitor import RealDatabaseMonitor
from app.analysis.query_analyzer import RealQueryAnalyzer
from app.ml.enhanced_predictor import enhanced_predictor
from app.ml.anomaly_detector import anomaly_detector
from app.recommendations.index_advisor import RealIndexAdvisor
from app.core.pipeline_integration import pipeline_integrator
from .schemas import (
    QueryExplainRequest, IndexAnalysisRequest, validate_time_range,
    validate_limit, validate_database_name, validate_table_name
)
logger = logging.getLogger(__name__)
public_router = APIRouter()
# Every route on this router requires a valid API key (or DISABLE_AUTH=true).
router = APIRouter(dependencies=[Depends(security_check)])
# Initialize components (constructors have no side effects)
monitor = RealDatabaseMonitor()
analyzer = RealQueryAnalyzer()
advisor = RealIndexAdvisor()
# Non-blocking ML predictions executor
ml_executor = ThreadPoolExecutor(max_workers=2)

def _explain_plan(query_text: str) -> Dict[str, Any]:
    """EXPLAIN QUERY PLAN for one read-only SQLite statement."""
    query = (query_text or "").strip().rstrip(";").strip()
    if not query:
        raise ValueError("Query text cannot be empty")
    first_word = query.split(None, 1)[0].upper()
    if first_word not in ("SELECT", "WITH"):
        raise ValueError("Only SELECT or WITH queries can be explained")
    if ";" in query:
        raise ValueError("Only a single SQL statement can be explained")
    if database.engine is None:
        raise ValueError("Database not initialized")
    dialect = database.engine.dialect.name
    if dialect != "sqlite":
        return {"dialect": dialect, "query": query, "plan": [],
                "note": "EXPLAIN is only implemented and tested for SQLite in this project"}
    # The statement is one SELECT/WITH (checked above); SQLite cannot bind a statement.
    with database.engine.connect() as conn:
        rows = conn.execute(text(f"EXPLAIN QUERY PLAN {query}")).fetchall()
    return {"dialect": dialect, "query": query,
            "plan": [{"id": r[0], "parent": r[1], "detail": str(r[3])} for r in rows]}

def _rule_suggestions(query_text: str, execution_plan: Dict[str, Any]) -> list:
    """Rule-based suggestions from the SQL text and the execution plan."""
    suggestions = []
    lowered = (query_text or "").lower()
    if "select *" in lowered:
        suggestions.append("Avoid SELECT *; list only the columns you need")
    if " where " not in f" {lowered} ":
        suggestions.append("The query has no WHERE clause; it may read the whole table")
    if "like '%" in lowered or 'like "%' in lowered:
        suggestions.append("A leading wildcard in LIKE cannot use a normal index")
    plan_text = " ".join(str(step.get("detail", "")) for step in execution_plan.get("plan", [])).upper()
    if "SCAN" in plan_text:
        suggestions.append("The plan contains a full table SCAN; consider an index on the filtered columns")
    if "TEMP B-TREE" in plan_text:
        suggestions.append("The plan uses a temporary B-tree (sort or group); an index on those columns may help")
    if not suggestions:
        suggestions.append("No obvious issue found by the rule-based checks")
    return suggestions

def _indexes_by_table() -> Dict[str, Any]:
    """List indexes per table using the SQLAlchemy inspector."""
    indexes: Dict[str, Any] = {}
    if database.engine is None:
        return indexes
    with database.engine.connect() as conn:
        inspector = sa_inspect(conn)
        for table in inspector.get_table_names():
            if not database.is_valid_identifier(table):
                continue
            indexes[table] = [
                {"name": idx.get("name"), "columns": list(idx.get("column_names") or []),
                 "unique": bool(idx.get("unique", False))}
                for idx in inspector.get_indexes(table)
            ]
    return indexes

def _iso(value: Any) -> Optional[str]:
    """ISO string for a datetime or a timestamp string from raw SQL."""
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)

def degraded_response(reason: str, prediction: Any = None, additional_data: Dict = None) -> Dict[str, Any]:
    """Standardized degraded mode response"""
    response = {
        "status": "degraded",
        "reason": reason,
        "prediction": prediction,
        "timestamp": datetime.now().isoformat()
    }
    if additional_data:
        response.update(additional_data)
    return response

@router.get("/pipeline/run")
async def run_pipeline(sample_query: Optional[str] = None) -> Dict[str, Any]:
    """Run complete pipeline and return integrated data"""
    try:
        # Use pipeline integrator for end-to-end data flow
        result = pipeline_integrator.run_full_pipeline(sample_query)
        if result.get('status') == 'success':
            return {
                "status": "success",
                "data": result.get('pipeline_data', {}),
                "components": result.get('components', {}),
                "execution_time": result.get('execution_time', 0)
            }
        else:
            return {
                "status": "error",
                "error": result.get('error', 'Unknown pipeline error'),
                "timestamp": datetime.now().isoformat()
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {str(e)}")

@router.get("/metrics")
async def get_current_metrics(
    security_info: Dict[str, Any] = Depends(security_check)
) -> Dict[str, Any]:
    """Get current database performance metrics with anomaly detection"""
    try:
        request_id = str(uuid.uuid4())
        logger.info(f"[{request_id}] Request received: Collecting metrics for client: {security_info.get('api_key_name', 'anonymous')}")
        # Get real system metrics with timeout protection
        try:
            system_metrics = monitor.get_system_metrics()
            logger.info("Real system metrics collected successfully")
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")
            raise HTTPException(status_code=500, detail=f"System metrics collection failed: {str(e)}")
        # Try to get database metrics (may fail without database)
        try:
            db_metrics = monitor.get_database_metrics()
            logger.info("Database metrics collected successfully")
        except Exception as e:
            logger.warning(f"Database metrics failed: {e}")
            db_metrics = {
                "status": "error",
                "error": str(e),
                "message": "Database not configured or not connected"
            }
        # Handle case where no real metrics available (never return fake "success")
        if not system_metrics or ('cpu' not in system_metrics and 'cpu_percent' not in system_metrics):
            logger.warning("No real system metrics available, returning degraded response")
            return degraded_response(
                "monitoring_unavailable",
                prediction=None,
                additional_data={
                    "data": {
                        "system_metrics": None,
                        "database_metrics": db_metrics,
                        "timestamp": datetime.now().isoformat(),
                        "data_source": "monitoring_unavailable"
                    }
                }
            )
        # Flatten nested metrics structure for API response
        flattened_metrics = {
            "cpu_percent": system_metrics.get('cpu', {}).get('cpu_percent', 0),
            "memory_percent": system_metrics.get('memory', {}).get('virtual_percent', 0),
            "disk_percent": system_metrics.get('disk', {}).get('disk_percent', 0),
            "connections": system_metrics.get('network', {}).get('connections_count', 0),
            "queries_per_second": system_metrics.get('queries_per_second', 0),
            "slow_queries": system_metrics.get('slow_queries', 0),
            "timestamp": system_metrics.get('timestamp', datetime.now().isoformat()),
            "collection_time": system_metrics.get('collection_time', 0),
            "data_source": system_metrics.get('data_source', 'psutil_monitoring')
        }
        # Perform anomaly detection on current metrics
        current_metrics_for_anomaly = {
            'cpu_usage': flattened_metrics['cpu_percent'],
            'memory_usage': flattened_metrics['memory_percent'],
            'disk_usage': flattened_metrics['disk_percent'],
            'queries_per_second': flattened_metrics['queries_per_second']
        }
        anomaly_results = anomaly_detector.detect_anomalies(current_metrics_for_anomaly)
        return {
            "status": "success",
            "data": {
                "system_metrics": flattened_metrics,
                "database_metrics": db_metrics,
                "anomaly_detection": anomaly_results,
                "timestamp": datetime.now().isoformat(),
                "data_source": "real_system_monitoring",
                "client_info": {
                    "authenticated": security_info.get("authenticated", False),
                    "api_key_name": security_info.get("api_key_name", "anonymous")
                }
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Metrics endpoint failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get metrics: {str(e)}")

@router.get("/metrics/history")
async def get_metrics_history(
    hours: int = Query(default=24, ge=1, le=720, description="Hours of history to retrieve (1-720)"),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Get historical metrics"""
    try:
        # Validate input
        hours = validate_time_range(hours)
        cutoff_time = datetime.now() - timedelta(hours=hours)
        # Parameterized query - SQL injection safe
        query = text("""
            SELECT
                timestamp,
                cpu_usage,
                memory_usage,
                disk_usage,
                connections,
                queries_per_second,
                slow_queries
            FROM database_metrics
            WHERE timestamp > :cutoff_time
            ORDER BY timestamp ASC
        """)
        result = db.execute(query, {"cutoff_time": cutoff_time})
        metrics = []
        for row in result:
            metrics.append({
                "timestamp": _iso(row[0]),
                "cpu_usage": row[1],
                "memory_usage": row[2],
                "disk_usage": row[3],
                "connections": row[4],
                "queries_per_second": row[5],
                "slow_queries": row[6]
            })
        return {
            "status": "success",
            "data": metrics,
            "count": len(metrics)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/queries/slow")
async def get_slow_queries(
    limit: int = Query(default=50, ge=1, le=1000, description="Maximum number of queries to return (1-1000)"),
    hours: int = Query(default=24, ge=1, le=168, description="Hours of history to search (1-168)"),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Get slow queries"""
    try:
        # Validate inputs
        limit = validate_limit(limit, default=50, max_limit=1000)
        hours = validate_time_range(hours)
        cutoff_time = datetime.now() - timedelta(hours=hours)
        # Parameterized query - SQL injection safe
        query = text("""
            SELECT
                query_text,
                execution_time,
                rows_examined,
                rows_returned,
                database_name,
                timestamp,
                user,
                host
            FROM query_logs
            WHERE is_slow = True
            AND timestamp > :cutoff_time
            ORDER BY execution_time DESC
            LIMIT :limit
        """)
        result = db.execute(query, {"cutoff_time": cutoff_time, "limit": limit})
        queries = []
        for row in result:
            queries.append({
                "query_text": row[0],
                "execution_time": row[1],
                "rows_examined": row[2],
                "rows_returned": row[3],
                "database_name": row[4],
                "timestamp": _iso(row[5]),
                "user": row[6],
                "host": row[7]
            })
        return {
            "status": "success",
            "data": queries,
            "count": len(queries)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/queries/analysis")
async def get_query_analysis(
    hours: int = Query(default=24, ge=1, le=168, description="Hours of history to analyze (1-168)"),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Get query analysis summary"""
    try:
        # Validate input
        hours = validate_time_range(hours)
        cutoff_time = datetime.now() - timedelta(hours=hours)
        # Parameterized query - SQL injection safe
        query = text("""
            SELECT
                query_text,
                execution_time,
                rows_examined,
                rows_returned,
                database_name,
                is_slow,
                timestamp
            FROM query_logs
            WHERE timestamp > :cutoff_time
        """)
        result = db.execute(query, {"cutoff_time": cutoff_time})
        queries = []
        for row in result:
            queries.append({
                "query_text": row[0],
                "execution_time": row[1],
                "rows_examined": row[2],
                "rows_returned": row[3],
                "database_name": row[4],
                "is_slow": row[5],
                "timestamp": row[6]
            })
        analysis = analyzer.analyze_query_patterns(queries)
        return {
            "status": "success",
            "data": analysis
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/queries/explain")
async def explain_query(
    query_request: QueryExplainRequest,
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Explain query execution plan"""
    try:
        # Pydantic validation handles input validation automatically
        query = query_request.query
        database = query_request.database
        execution_plan = _explain_plan(query)
        optimizations = _rule_suggestions(query, execution_plan)
        return {
            "status": "success",
            "data": {
                "execution_plan": execution_plan,
                "optimizations": optimizations
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/predictions")
async def get_resource_predictions(
    hours_ahead: int = Query(default=1, ge=1, le=168, description="Forecast horizon in hours (1-168); default 1"),
    security_info: Dict[str, Any] = Depends(security_check),
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Get h-step resource usage predictions with anomaly detection.

    The horizon is hours_ahead (default 1 hour). The predictor uses the
    leak-free features in app.ml.features and the model classes of the
    forecast evaluation; a new horizon is fitted on demand and cached.
    """
    try:
        logger.info(f"Generating enhanced predictions for client: {security_info.get('api_key_name', 'anonymous')}")
        # Validate input
        hours_ahead = validate_time_range(hours_ahead)
        # Use enhanced predictor with anomaly detection (NON-BLOCKING)
        try:
            # NON-BLOCKING: Submit ML prediction to thread pool
            future = ml_executor.submit(
                enhanced_predictor.predict_with_anomaly_detection,
                horizon_hours=hours_ahead,
            )
            # Get result with timeout fallback (first call for a new horizon fits models)
            try:
                predictions = future.result(timeout=30)
            except Exception:
                logger.warning("ML prediction timeout, using fallback")
                return degraded_response("ml_timeout", None)
            if not predictions:
                logger.error("No predictions generated by enhanced predictor")
                return degraded_response("ml_no_predictions", None, {
                    "error": "Enhanced prediction system unavailable"
                })
        except Exception as e:
            logger.error(f"Enhanced prediction failed: {e}")
            return degraded_response("ml_failure", None, {
                "error": f"Enhanced prediction failed: {str(e)}"
            })
        # Format predictions for API response
        formatted_predictions = {}
        for resource, prediction_result in predictions.items():
            formatted_predictions[resource] = {
                "predicted_usage": round(prediction_result.predicted_usage, 2),
                "confidence": round(prediction_result.confidence, 3),
                "trend": prediction_result.trend,
                "anomaly_detected": prediction_result.anomaly_detected,
                "anomaly_info": prediction_result.anomaly_info,
                "feature_importance": prediction_result.feature_importance,
                "prediction_horizon": prediction_result.prediction_horizon,
                "model_version": prediction_result.model_version,
                "training_samples": prediction_result.training_samples
            }
        # Get model information
        model_info = enhanced_predictor.get_model_info()
        return {
            "status": "success",
            "data": {
                "predictions": formatted_predictions,
                "model_info": model_info,
                "prediction_horizon": hours_ahead,
                "timestamp": datetime.now().isoformat(),
                "data_source": "enhanced_ml_predictions",
                "client_info": {
                    "authenticated": security_info.get("authenticated", False),
                    "api_key_name": security_info.get("api_key_name", "anonymous")
                }
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in predictions endpoint: {e}")
        return {
            "status": "error",
            "error": f"Unexpected error: {str(e)}",
            "error_type": "unexpected_error",
            "timestamp": datetime.now().isoformat()
        }

@router.get("/enhanced/metrics/history")
async def get_enhanced_metrics_history(
    hours: int = Query(default=24, ge=1, le=168, description="Hours of history to retrieve (1-168)"),
    security_info: Dict[str, Any] = Depends(security_check),
    db: Session = Depends(get_db)
):
    """Get enhanced time-series metrics with anomaly detection"""
    try:
        # Validate input
        hours = validate_time_range(hours)
        cutoff_time = datetime.now() - timedelta(hours=hours)
        # Enhanced query with more data points for time-series
        query = text("""
            SELECT
                timestamp,
                cpu_usage,
                memory_usage,
                disk_usage,
                connections,
                queries_per_second,
                slow_queries
            FROM database_metrics
            WHERE timestamp > :cutoff_time
            ORDER BY timestamp ASC
        """)
        result = db.execute(query, {"cutoff_time": cutoff_time})
        metrics = []
        for row in result:
            metrics.append({
                "timestamp": _iso(row[0]),
                "cpu_usage": row[1],
                "memory_usage": row[2],
                "disk_usage": row[3],
                "connections": row[4],
                "queries_per_second": row[5],
                "slow_queries": row[6]
            })
        # Perform anomaly detection on historical data
        anomalies_in_period = []
        if metrics:
            for metric_point in metrics:
                current_metrics = {
                    'cpu_usage': metric_point['cpu_usage'],
                    'memory_usage': metric_point['memory_usage'],
                    'disk_usage': metric_point['disk_usage'],
                    'queries_per_second': metric_point['queries_per_second']
                }
                anomaly_result = anomaly_detector.detect_anomalies(current_metrics)
                if anomaly_result.get('has_anomalies'):
                    anomalies_in_period.append({
                        "timestamp": metric_point['timestamp'],
                        "anomalies": anomaly_result['anomalies']
                    })
        return {
            "status": "success",
            "data": {
                "metrics": metrics,
                "anomalies": anomalies_in_period,
                "period_hours": hours,
                "total_points": len(metrics),
                "anomaly_count": len(anomalies_in_period),
                "data_quality": {
                    "expected_points": hours * 6,  # Assuming 10-minute intervals
                    "actual_points": len(metrics),
                    "completeness": len(metrics) / (hours * 6) if hours > 0 else 0
                }
            },
            "client_info": {
                "authenticated": security_info.get("authenticated", False),
                "api_key_name": security_info.get("api_key_name", "anonymous")
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Enhanced metrics history failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/queries/insights")
async def get_query_insights(
    hours_back: int = Query(default=24, ge=1, le=168, description="Hours of history to analyze (1-168)"),
    security_info: Dict[str, Any] = Depends(security_check),
    db: Session = Depends(get_db)
):
    """Get advanced database query insights"""
    try:
        # Validate input
        hours_back = validate_time_range(hours_back)
        cutoff_time = datetime.now() - timedelta(hours=hours_back)
        # Get comprehensive query analysis
        insights_query = text("""
            SELECT
                query_text,
                execution_time,
                rows_examined,
                rows_returned,
                database_name,
                timestamp,
                user,
                host,
                COUNT(*) as frequency,
                AVG(execution_time) as avg_execution_time,
                MAX(execution_time) as max_execution_time,
                SUM(rows_examined) as total_rows_examined,
                SUM(rows_returned) as total_rows_returned
            FROM query_logs
            WHERE timestamp > :cutoff_time
            AND query_text IS NOT NULL
            AND query_text != ''
            GROUP BY
                SUBSTR(query_text, 1, 200),
                database_name,
                user,
                host
            HAVING COUNT(*) >= 1
            ORDER BY frequency DESC, avg_execution_time DESC
            LIMIT 100
        """)
        result = db.execute(insights_query, {"cutoff_time": cutoff_time})
        insights = []
        slow_queries = []
        frequent_queries = []
        inefficient_queries = []
        for row in result:
            query_insight = {
                "query_text": row[0][:200] + "..." if len(row[0]) > 200 else row[0],
                "execution_time": float(row[1]),
                "rows_examined": int(row[2]) if row[2] else 0,
                "rows_returned": int(row[3]) if row[3] else 0,
                "database_name": row[4] or 'unknown',
                "timestamp": _iso(row[5]),
                "user": row[6] or 'unknown',
                "host": row[7] or 'unknown',
                "frequency": int(row[8]),
                "avg_execution_time": float(row[9]),
                "max_execution_time": float(row[10]),
                "total_rows_examined": int(row[11]) if row[11] else 0,
                "total_rows_returned": int(row[12]) if row[12] else 0,
                "efficiency_ratio": (int(row[3]) if row[3] else 0) / (int(row[2]) if row[2] and row[2] > 0 else 1)
            }
            insights.append(query_insight)
            # Categorize queries
            if query_insight["avg_execution_time"] > 1.0:  # Slow queries
                slow_queries.append(query_insight)
            if query_insight["frequency"] > 10:  # Frequent queries
                frequent_queries.append(query_insight)
            if query_insight["efficiency_ratio"] < 0.1:  # Inefficient queries
                inefficient_queries.append(query_insight)
        # Calculate summary statistics
        total_queries = len(insights)
        avg_execution_time = sum(q["avg_execution_time"] for q in insights) / total_queries if total_queries > 0 else 0
        total_frequency = sum(q["frequency"] for q in insights)
        return {
            "status": "success",
            "data": {
                "summary": {
                    "total_unique_queries": total_queries,
                    "total_executions": total_frequency,
                    "avg_execution_time": round(avg_execution_time, 3),
                    "analysis_period_hours": hours_back,
                    "slow_query_count": len(slow_queries),
                    "frequent_query_count": len(frequent_queries),
                    "inefficient_query_count": len(inefficient_queries)
                },
                "top_slow_queries": sorted(slow_queries, key=lambda x: x["avg_execution_time"], reverse=True)[:10],
                "top_frequent_queries": sorted(frequent_queries, key=lambda x: x["frequency"], reverse=True)[:10],
                "top_inefficient_queries": sorted(inefficient_queries, key=lambda x: x["efficiency_ratio"])[:10],
                "all_insights": insights
            },
            "client_info": {
                "authenticated": security_info.get("authenticated", False),
                "api_key_name": security_info.get("api_key_name", "anonymous")
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query insights failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Register the remaining routes on the same router objects.
from . import routes_extra  # noqa: E402,F401
