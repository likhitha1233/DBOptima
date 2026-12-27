"""Extended API routes (anomaly, predictions history, recommendations, indexes, monitoring,
dashboard summary, top queries, metrics summary, public health, last records).

They register on the same router objects as routes.py. routes.py imports this
module at its end, after the shared components and helpers exist.
"""

from datetime import datetime, timedelta
import logging
from typing import Dict, Optional, Any

from fastapi import Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core import database
from app.core.database import get_db
from app.core.security import security_check
from app.monitoring.db_monitor import RealDatabaseMonitor
from app.ml.enhanced_predictor import enhanced_predictor
from app.ml.anomaly_detector import anomaly_detector
from app.core.pipeline_integration import pipeline_integrator
from .schemas import (
    IndexAnalysisRequest, validate_time_range, validate_limit, validate_database_name, validate_table_name,
)
from .routes import (
    router, public_router, monitor, advisor, degraded_response, _iso, _indexes_by_table,
)

logger = logging.getLogger(__name__)

@router.get("/anomaly/status")
async def get_anomaly_status(
    security_info: Dict[str, Any] = Depends(security_check)
):
    """Get current anomaly detection status and summary"""
    try:
        # Get anomaly detector summary
        anomaly_summary = anomaly_detector.get_anomaly_summary()
        # Get current metrics for immediate anomaly check
        try:
            system_metrics = monitor.get_system_metrics()
            current_metrics = {
                'cpu_usage': system_metrics.get('cpu', {}).get('cpu_percent', 0),
                'memory_usage': system_metrics.get('memory', {}).get('virtual_percent', 0),
                'disk_usage': system_metrics.get('disk', {}).get('disk_percent', 0),
                'queries_per_second': system_metrics.get('queries_per_second', 0)
            }
            current_anomalies = anomaly_detector.detect_anomalies(current_metrics)
        except Exception as e:
            logger.error(f"Failed to get current metrics for anomaly check: {e}")
            current_anomalies = {"has_anomalies": False, "error": str(e)}
        return {
            "status": "success",
            "data": {
                "current_anomalies": current_anomalies,
                "anomaly_summary": anomaly_summary,
                "detector_status": {
                    "models_trained": anomaly_summary.get("model_status", {}),
                    "data_points_available": anomaly_summary.get("data_points_trained_on", {}),
                    "detection_methods": {
                        "rolling_statistics": True,
                        "isolation_forest": any(anomaly_summary.get("model_status", {}).values())
                    }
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
        logger.error(f"Anomaly status failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/predictions/history")
async def get_prediction_history(
    hours: int = Query(default=168, ge=1, le=720, description="Hours of history to retrieve (1-720)"),
    db: Session = Depends(get_db)
):
    """Get historical predictions"""
    try:
        # Validate input
        hours = validate_time_range(hours)
        cutoff_time = datetime.now() - timedelta(hours=hours)
        # Parameterized query - SQL injection safe
        query = text("""
            SELECT
                timestamp,
                prediction_horizon,
                predicted_cpu,
                predicted_memory,
                predicted_disk,
                confidence_score,
                model_version
            FROM performance_predictions
            WHERE timestamp > :cutoff_time
            ORDER BY timestamp DESC
        """)
        result = db.execute(query, {"cutoff_time": cutoff_time})
        predictions = []
        for row in result:
            predictions.append({
                "timestamp": _iso(row[0]),
                "prediction_horizon": row[1],
                "predicted_cpu": row[2],
                "predicted_memory": row[3],
                "predicted_disk": row[4],
                "confidence_score": row[5],
                "model_version": row[6]
            })
        return {
            "status": "success",
            "data": predictions,
            "count": len(predictions)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/recommendations/indexes")
async def get_index_recommendations(
    hours_back: int = Query(default=24, ge=1, le=168, description="Hours of history to analyze (1-168)"),
    db: Session = Depends(get_db)
):
    """Get index recommendations based on real system metrics"""
    try:
        logger.info("Generating rule-based recommendations from real system metrics...")
        # Validate input
        hours_back = validate_time_range(hours_back)
        # Get current system metrics
        try:
            system_metrics = monitor.get_system_metrics()
            logger.info("System metrics collected for recommendations")
        except Exception as e:
            logger.error(f"Failed to get system metrics: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to collect system metrics: {str(e)}")
        # Extract key metrics from nested structure
        cpu_usage = float(system_metrics.get('cpu', {}).get('cpu_percent', 0))
        memory_usage = float(system_metrics.get('memory', {}).get('virtual_percent', 0))
        disk_usage = float(system_metrics.get('disk', {}).get('disk_percent', 0))
        connections = int(system_metrics.get('network', {}).get('connections_count', 0))
        slow_queries = int(system_metrics.get('slow_queries', 0))
        queries_per_second = int(system_metrics.get('queries_per_second', 0))
        logger.info(f"Metrics for recommendations: CPU={cpu_usage}%, Memory={memory_usage}%, Slow Queries={slow_queries}")
        # Generate rule-based recommendations
        recommendations = []
        # CPU-based recommendations
        if cpu_usage > 80:
            recommendations.append({
                "type": "index_optimization",
                "reason": f"High CPU usage detected ({cpu_usage:.1f}%). Adding proper indexes can reduce CPU load.",
                "confidence": min(0.9, 0.5 + (cpu_usage - 80) * 0.05),
                "priority": "high",
                "action": "Create indexes on frequently queried columns"
            })
        elif cpu_usage > 60:
            recommendations.append({
                "type": "query_optimization",
                "reason": f"Elevated CPU usage ({cpu_usage:.1f}%). Consider optimizing slow queries.",
                "confidence": 0.7,
                "priority": "medium",
                "action": "Review and optimize query execution plans"
            })
        # Memory-based recommendations
        if memory_usage > 85:
            recommendations.append({
                "type": "caching",
                "reason": f"High memory usage ({memory_usage:.1f}%). Implement caching to reduce memory pressure.",
                "confidence": min(0.9, 0.6 + (memory_usage - 85) * 0.04),
                "priority": "high",
                "action": "Implement query result caching and connection pooling"
            })
        elif memory_usage > 70:
            recommendations.append({
                "type": "memory_optimization",
                "reason": f"Moderate memory usage ({memory_usage:.1f}%). Monitor memory-intensive operations.",
                "confidence": 0.6,
                "priority": "low",
                "action": "Optimize memory allocation and reduce unnecessary data loading"
            })
        # Slow query recommendations
        if slow_queries > 10:
            recommendations.append({
                "type": "query_analysis",
                "reason": f"High number of slow queries ({slow_queries}). Immediate optimization required.",
                "confidence": min(0.95, 0.7 + slow_queries * 0.02),
                "priority": "critical",
                "action": "Analyze and optimize slow queries, add missing indexes"
            })
        elif slow_queries > 5:
            recommendations.append({
                "type": "index_review",
                "reason": f"Moderate slow query count ({slow_queries}). Review indexing strategy.",
                "confidence": 0.7,
                "priority": "medium",
                "action": "Review existing indexes and query patterns"
            })
        # Connection-based recommendations
        if connections > 200:
            recommendations.append({
                "type": "connection_pooling",
                "reason": f"High connection count ({connections}). Implement connection pooling.",
                "confidence": 0.8,
                "priority": "high",
                "action": "Configure connection pooling and optimize connection lifecycle"
            })
        # Query volume recommendations
        if queries_per_second > 100:
            recommendations.append({
                "type": "performance_tuning",
                "reason": f"High query volume ({queries_per_second} QPS). Consider database tuning.",
                "confidence": 0.75,
                "priority": "medium",
                "action": "Optimize database configuration for high throughput"
            })
        # Disk usage recommendations
        if disk_usage > 90:
            recommendations.append({
                "type": "storage_optimization",
                "reason": f"High disk usage ({disk_usage:.1f}%). Implement data archiving.",
                "confidence": 0.8,
                "priority": "high",
                "action": "Archive old data and implement data retention policies"
            })
        # Always provide at least one recommendation if none were generated
        if not recommendations:
            recommendations.append({
                "type": "monitoring",
                "reason": "System metrics are within acceptable ranges. Continue monitoring.",
                "confidence": 0.5,
                "priority": "info",
                "action": "Maintain current monitoring and optimization practices"
            })
        logger.info(f"Generated {len(recommendations)} recommendations")
        return {
            "status": "success",
            "data": recommendations,
            "count": len(recommendations),
            "analysis_status": "success",
            "queries_analyzed": slow_queries,
            "metrics_analyzed": {
                "cpu_usage": cpu_usage,
                "memory_usage": memory_usage,
                "disk_usage": disk_usage,
                "connections": connections,
                "slow_queries": slow_queries,
                "queries_per_second": queries_per_second
            },
            "data_source": "rule_based_analysis"
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Recommendations endpoint failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/recommendations/analyze")
async def analyze_indexes(
    analysis_request: IndexAnalysisRequest,
    db: Session = Depends(get_db)
):
    """Analyze specific table for index recommendations"""
    try:
        # Pydantic validation handles input validation automatically
        table_name = analysis_request.table_name
        database_name = analysis_request.database_name
        min_queries = analysis_request.min_queries
        table_name = validate_table_name(table_name)
        workload = advisor.analyze_query_workload(hours_back=168)
        recommendations = [
            rec for rec in workload.get('recommendations', [])
            if getattr(rec, 'table_name', None) == table_name
        ]
        analysis = {
            "status": "success",
            "table_name": table_name,
            "database_name": database_name,
            "queries_analyzed": workload.get('queries_analyzed', 0),
            "tables_analyzed": workload.get('tables_analyzed', 0),
            "min_queries": min_queries,
            "recommendations": recommendations,
            "analysis_timestamp": datetime.now().isoformat(),
        }
        return {
            "status": "success",
            "data": analysis,
            "queries_analyzed": analysis['queries_analyzed'],
            "tables_analyzed": analysis['tables_analyzed'],
            "recommendations_count": len(recommendations)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/indexes/existing")
async def get_existing_indexes(
    database_name: Optional[str] = Query(default=None, max_length=64, description="Database name to filter indexes"),
    db: Session = Depends(get_db)
):
    """Get existing indexes"""
    try:
        # Validate input
        database_name = validate_database_name(database_name)
        indexes = _indexes_by_table()
        return {
            "status": "success",
            "data": {
                "database": database_name or database.settings.db_name,
                "indexes": indexes,
                "table_count": len(indexes),
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/indexes/utilization")
async def get_index_utilization(
    database_name: Optional[str] = Query(default=None, max_length=64, description="Database name to filter utilization"),
    db: Session = Depends(get_db)
):
    """Get index utilization statistics"""
    try:
        # Validate input
        database_name = validate_database_name(database_name)
        # Check for SQL injection patterns
        dangerous_chars = ["'", '"', ';', '--', '/*', '*/', 'DROP', 'DELETE']
        if database_name:
            db_name_upper = database_name.upper()
            for char in dangerous_chars:
                if char in db_name_upper:
                    raise HTTPException(status_code=400, detail="Invalid database name")
        indexes = _indexes_by_table()
        utilization = {
            "database": database_name or database.settings.db_name,
            "supported": False,
            "message": ("Index usage counters are not available on SQLite. Use EXPLAIN QUERY PLAN "
                        "on a single query (POST /api/v1/queries/explain) to see which index the planner uses."),
            "indexes": indexes,
            "table_count": len(indexes),
        }
        return {
            "status": "success",
            "data": utilization
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/monitoring/start")
async def start_monitoring():
    """Start monitoring service"""
    try:
        # Get monitoring summary
        summary = monitor.get_monitoring_summary()
        return {
            "status": "success",
            "data": summary,
            "message": "Monitoring data collected"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/dashboard/summary")
async def get_dashboard_summary(db: Session = Depends(get_db)):
    """Get summary data for dashboard"""
    try:
        # Get current metrics
        current_metrics = monitor.get_system_metrics()
        db_metrics = monitor.get_database_metrics()
        # Get recent slow queries count - Parameterized query
        cutoff_time = datetime.now() - timedelta(hours=24)
        slow_query_count_query = text("""
            SELECT COUNT(*) FROM query_logs
            WHERE is_slow = True
            AND timestamp > :cutoff_time
        """)
        result = db.execute(slow_query_count_query, {"cutoff_time": cutoff_time})
        slow_queries_today = result.fetchone()[0]
        # Get total queries today - Parameterized query
        total_query_count_query = text("""
            SELECT COUNT(*) FROM query_logs
            WHERE timestamp > :cutoff_time
        """)
        result = db.execute(total_query_count_query, {"cutoff_time": cutoff_time})
        total_queries_today = result.fetchone()[0]
        # Get integrated pipeline data
        try:
            # Run full pipeline for comprehensive dashboard data
            pipeline_data = pipeline_integrator.run_full_pipeline()
            # Extract component data for dashboard
            system_metrics = pipeline_data.get('metrics', {}).get('system', {})
            database_metrics = pipeline_data.get('metrics', {}).get('database', {})
            query_metrics = pipeline_data.get('metrics', {}).get('queries', {})
            ml_predictions = pipeline_data.get('predictions', {})
            recommendations = pipeline_data.get('recommendations', [])
            # Format predictions for dashboard (pipeline returns PredictionResult objects)
            latest_prediction = {}
            if isinstance(ml_predictions, dict) and not ml_predictions.get('error'):
                for resource in ('cpu_usage', 'memory_usage', 'disk_usage'):
                    result = ml_predictions.get(resource)
                    if result is None:
                        continue
                    latest_prediction[resource] = {
                        'predicted_usage': round(float(result.predicted_usage), 2),
                        'confidence': round(float(result.confidence), 3),
                        'model_type': result.model_version,
                        'trend': result.trend,
                        'anomaly_detected': bool(result.anomaly_detected)
                    }
        except Exception as e:
            logger.error(f"Failed to get pipeline data for dashboard: {e}")
            # Hard fail into degraded state (no hardcoded predictions)
            system_metrics = {}
            database_metrics = {}
            query_metrics = {}
            ml_predictions = {}
            recommendations = []
            latest_prediction = {}
        # Get recommendations summary
        recommendations_summary = advisor.get_recommendations_summary()
        summary = {
            "current_metrics": {**current_metrics, **db_metrics},
            "query_stats": {
                "slow_queries_today": slow_queries_today,
                "total_queries_today": total_queries_today,
                "slow_query_percentage": (slow_queries_today / total_queries_today * 100) if total_queries_today > 0 else 0
            },
            "predictions": latest_prediction,
            "recommendations": recommendations_summary
        }
        if not latest_prediction:
            return degraded_response(
                "pipeline_unavailable_for_dashboard",
                prediction=None,
                additional_data={"data": summary}
            )
        return {"status": "success", "data": summary}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/queries/top")
async def get_top_queries(
    limit: int = Query(default=10, ge=1, le=100, description="Maximum number of queries to return (1-100)"),
    hours: int = Query(default=24, ge=1, le=168, description="Hours of history to analyze (1-168)"),
    sort_by: str = Query(default="execution_time", description="Sort by field (execution_time, rows_examined, rows_returned, timestamp)"),
    db: Session = Depends(get_db)
):
    """Get top resource-intensive queries"""
    try:
        # Validate inputs
        limit = validate_limit(limit, default=10, max_limit=100)
        hours = validate_time_range(hours)
        # Validate sort_by parameter
        valid_sort_fields = ["execution_time", "rows_examined", "rows_returned", "timestamp"]
        if sort_by not in valid_sort_fields:
            raise HTTPException(
                status_code=400,
                detail=f"sort_by must be one of: {', '.join(valid_sort_fields)}"
            )
        cutoff_time = datetime.now() - timedelta(hours=hours)
        query_template = f"""
            SELECT
                query_text,
                execution_time,
                rows_examined,
                rows_returned,
                database_name,
                timestamp,
                user,
                host,
                is_slow
            FROM query_logs
            WHERE timestamp > :cutoff_time
            ORDER BY {sort_by} DESC
            LIMIT :limit
        """
        query = text(query_template)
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
                "host": row[7],
                "is_slow": row[8]
            })
        return {
            "status": "success",
            "data": queries,
            "count": len(queries),
            "sort_by": sort_by,
            "hours": hours
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/metrics/summary")
async def get_metrics_summary(
    hours: int = Query(default=24, ge=1, le=168, description="Hours of history to summarize (1-168)"),
    db: Session = Depends(get_db)
):
    """Get metrics summary statistics"""
    try:
        # Validate input
        hours = validate_time_range(hours)
        cutoff_time = datetime.now() - timedelta(hours=hours)
        # Parameterized query for aggregated metrics
        query = text("""
            SELECT
                AVG(cpu_usage) as avg_cpu,
                MAX(cpu_usage) as max_cpu,
                MIN(cpu_usage) as min_cpu,
                AVG(memory_usage) as avg_memory,
                MAX(memory_usage) as max_memory,
                MIN(memory_usage) as min_memory,
                AVG(disk_usage) as avg_disk,
                MAX(disk_usage) as max_disk,
                MIN(disk_usage) as min_disk,
                AVG(connections) as avg_connections,
                MAX(connections) as max_connections,
                AVG(queries_per_second) as avg_qps,
                MAX(queries_per_second) as max_qps,
                COUNT(*) as sample_count
            FROM database_metrics
            WHERE timestamp > :cutoff_time
        """)
        result = db.execute(query, {"cutoff_time": cutoff_time})
        row = result.fetchone()
        if row and row[12] > 0:  # sample_count > 0
            summary = {
                "cpu": {
                    "average": float(row[0]) if row[0] else 0,
                    "maximum": float(row[1]) if row[1] else 0,
                    "minimum": float(row[2]) if row[2] else 0
                },
                "memory": {
                    "average": float(row[3]) if row[3] else 0,
                    "maximum": float(row[4]) if row[4] else 0,
                    "minimum": float(row[5]) if row[5] else 0
                },
                "disk": {
                    "average": float(row[6]) if row[6] else 0,
                    "maximum": float(row[7]) if row[7] else 0,
                    "minimum": float(row[8]) if row[8] else 0
                },
                "connections": {
                    "average": float(row[9]) if row[9] else 0,
                    "maximum": float(row[10]) if row[10] else 0
                },
                "queries_per_second": {
                    "average": float(row[11]) if row[11] else 0,
                    "maximum": float(row[12]) if row[12] else 0
                },
                "sample_count": row[13],
                "hours_analyzed": hours
            }
        else:
            summary = {
                "error": "No data found for the specified time range",
                "hours_analyzed": hours
            }
        return {
            "status": "success",
            "data": summary
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@public_router.get("/ping")
async def ping():
    """Simple ping endpoint for testing"""
    return {
        "status": "success",
        "message": "pong",
        "timestamp": datetime.now().isoformat()
    }

@public_router.get("/health")
async def health_check():
    """Health check endpoint - returns system, database, and ML status"""
    try:
        # Check database health
        try:
            from ..core.database import health_check as db_health_check
            db_health = db_health_check()
            db_status = "healthy" if db_health.get('status') == 'healthy' else "unhealthy"
            db_message = db_health.get('message', 'Unknown')
        except Exception as e:
            db_status = "error"
            db_message = str(e)
        # Check ML predictor status
        try:
            model_info = enhanced_predictor.get_model_info()
            trained = sum(1 for info in model_info.values() if info.get("status") != "not_trained")
            ml_status = "healthy" if trained else "degraded"
            ml_message = f"{trained}/{len(model_info)} models trained"
        except Exception as e:
            ml_status = "error"
            ml_message = str(e)
        # Check monitoring status
        try:
            monitor = RealDatabaseMonitor()
            metrics = monitor.get_system_metrics()
            monitoring_status = "healthy"
            monitoring_message = "System monitoring operational"
        except Exception as e:
            monitoring_status = "error"
            monitoring_message = str(e)
        # Overall system status
        overall_status = "healthy"
        if db_status == "error" or ml_status == "error" or monitoring_status == "error":
            overall_status = "degraded"
        return {
            "status": overall_status,
            "timestamp": datetime.now().isoformat(),
            "components": {
                "database": {
                    "status": db_status,
                    "message": db_message
                },
                "ml": {
                    "status": ml_status,
                    "message": ml_message
                },
                "monitoring": {
                    "status": monitoring_status,
                    "message": monitoring_message
                }
            }
        }
    except Exception as e:
        return {
            "status": "error",
            "timestamp": datetime.now().isoformat(),
            "error": str(e)
        }

@router.get("/metrics/last-records")
async def get_last_metrics_records(db: Session = Depends(get_db)):
    """Get last 10 records from database_metrics table"""
    try:
        query = text("""
            SELECT cpu_usage, memory_usage, disk_usage, connections,
                   queries_per_second, slow_queries, timestamp
            FROM database_metrics
            ORDER BY timestamp DESC
            LIMIT 10
        """)
        result = db.execute(query)
        rows = result.fetchall()
        records = []
        for row in rows:
            records.append({
                "cpu_usage": float(row[0]) if row[0] else 0,
                "memory_usage": float(row[1]) if row[1] else 0,
                "disk_usage": float(row[2]) if row[2] else 0,
                "connections": int(row[3]) if row[3] else 0,
                "queries_per_second": float(row[4]) if row[4] else 0,
                "slow_queries": int(row[5]) if row[5] else 0,
                "timestamp": _iso(row[6])
            })
        return {
            "status": "success",
            "data": {
                "records": records,
                "count": len(records)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
