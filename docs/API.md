# DBOptima API reference

Generated from the app's OpenAPI schema by `scripts/export_openapi.py`. Do not edit by hand.

- Title: DBOptima - AI Database Performance Optimizer
- Version: 2.0.0
- OpenAPI: 3.1.0

Authentication: send `Authorization: Bearer <API key>` on every route marked **Bearer API key**.
Routes marked **public** need no key. `DISABLE_AUTH=true` turns authentication off for development only.

## Routes

| Method | Path | Auth | Summary |
| --- | --- | --- | --- |
| `GET` | `/` | public | Root |
| `GET` | `/api/v1/anomaly/status` | Bearer API key | Get Anomaly Status |
| `GET` | `/api/v1/dashboard/summary` | Bearer API key | Get Dashboard Summary |
| `GET` | `/api/v1/enhanced/metrics/history` | Bearer API key | Get Enhanced Metrics History |
| `GET` | `/api/v1/health` | public | Health Check |
| `GET` | `/api/v1/indexes/existing` | Bearer API key | Get Existing Indexes |
| `GET` | `/api/v1/indexes/utilization` | Bearer API key | Get Index Utilization |
| `GET` | `/api/v1/metrics` | Bearer API key | Get Current Metrics |
| `GET` | `/api/v1/metrics/history` | Bearer API key | Get Metrics History |
| `GET` | `/api/v1/metrics/last-records` | Bearer API key | Get Last Metrics Records |
| `GET` | `/api/v1/metrics/summary` | Bearer API key | Get Metrics Summary |
| `POST` | `/api/v1/monitoring/start` | Bearer API key | Start Monitoring |
| `GET` | `/api/v1/ping` | public | Ping |
| `GET` | `/api/v1/pipeline/run` | Bearer API key | Run Pipeline |
| `GET` | `/api/v1/predictions` | Bearer API key | Get Resource Predictions |
| `GET` | `/api/v1/predictions/history` | Bearer API key | Get Prediction History |
| `GET` | `/api/v1/queries/analysis` | Bearer API key | Get Query Analysis |
| `POST` | `/api/v1/queries/explain` | Bearer API key | Explain Query |
| `GET` | `/api/v1/queries/insights` | Bearer API key | Get Query Insights |
| `GET` | `/api/v1/queries/slow` | Bearer API key | Get Slow Queries |
| `GET` | `/api/v1/queries/top` | Bearer API key | Get Top Queries |
| `POST` | `/api/v1/recommendations/analyze` | Bearer API key | Analyze Indexes |
| `GET` | `/api/v1/recommendations/indexes` | Bearer API key | Get Index Recommendations |
| `GET` | `/health` | public | Health |
| `GET` | `/info` | Bearer API key | Info |
| `GET` | `/ping` | public | Ping |
| `GET` | `/system/status` | Bearer API key | System Status |

## Endpoints

All responses are JSON. Error responses use FastAPI's `{"detail": ...}` shape.

### `GET /`

Root

- Auth: public

Public root endpoint with API locations.

### `GET /api/v1/anomaly/status`

Get Anomaly Status

- Auth: Bearer API key

Get current anomaly detection status and summary

### `GET /api/v1/dashboard/summary`

Get Dashboard Summary

- Auth: Bearer API key

Get summary data for dashboard

### `GET /api/v1/enhanced/metrics/history`

Get Enhanced Metrics History

- Auth: Bearer API key

Get enhanced time-series metrics with anomaly detection

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours` | query | no | integer | 24 |

### `GET /api/v1/health`

Health Check

- Auth: public

Health check endpoint - returns system, database, and ML status

### `GET /api/v1/indexes/existing`

Get Existing Indexes

- Auth: Bearer API key

Get existing indexes

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `database_name` | query | no | string or null |  |

### `GET /api/v1/indexes/utilization`

Get Index Utilization

- Auth: Bearer API key

Get index utilization statistics

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `database_name` | query | no | string or null |  |

### `GET /api/v1/metrics`

Get Current Metrics

- Auth: Bearer API key

Get current database performance metrics with anomaly detection

### `GET /api/v1/metrics/history`

Get Metrics History

- Auth: Bearer API key

Get historical metrics

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours` | query | no | integer | 24 |

### `GET /api/v1/metrics/last-records`

Get Last Metrics Records

- Auth: Bearer API key

Get last 10 records from database_metrics table

### `GET /api/v1/metrics/summary`

Get Metrics Summary

- Auth: Bearer API key

Get metrics summary statistics

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours` | query | no | integer | 24 |

### `POST /api/v1/monitoring/start`

Start Monitoring

- Auth: Bearer API key

Start monitoring service

### `GET /api/v1/ping`

Ping

- Auth: public

Simple ping endpoint for testing

### `GET /api/v1/pipeline/run`

Run Pipeline

- Auth: Bearer API key

Run complete pipeline and return integrated data

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `sample_query` | query | no | string or null |  |

### `GET /api/v1/predictions`

Get Resource Predictions

- Auth: Bearer API key

Get h-step resource usage predictions with anomaly detection.

The horizon is hours_ahead (default 1 hour). The predictor uses the
leak-free features in app.ml.features and the model classes of the
forecast evaluation; a new horizon is fitted on demand and cached.

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours_ahead` | query | no | integer | 1 |

### `GET /api/v1/predictions/history`

Get Prediction History

- Auth: Bearer API key

Get historical predictions

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours` | query | no | integer | 168 |

### `GET /api/v1/queries/analysis`

Get Query Analysis

- Auth: Bearer API key

Get query analysis summary

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours` | query | no | integer | 24 |

### `POST /api/v1/queries/explain`

Explain Query

- Auth: Bearer API key

Explain query execution plan

Request body (application/json): `QueryExplainRequest`

| Field | Type | Required |
| --- | --- | --- |
| `query` | string | yes |
| `database` | string or null | no |

### `GET /api/v1/queries/insights`

Get Query Insights

- Auth: Bearer API key

Get advanced database query insights

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours_back` | query | no | integer | 24 |

### `GET /api/v1/queries/slow`

Get Slow Queries

- Auth: Bearer API key

Get slow queries

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `limit` | query | no | integer | 50 |
| `hours` | query | no | integer | 24 |

### `GET /api/v1/queries/top`

Get Top Queries

- Auth: Bearer API key

Get top resource-intensive queries

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `limit` | query | no | integer | 10 |
| `hours` | query | no | integer | 24 |
| `sort_by` | query | no | string | execution_time |

### `POST /api/v1/recommendations/analyze`

Analyze Indexes

- Auth: Bearer API key

Analyze specific table for index recommendations

Request body (application/json): `IndexAnalysisRequest`

| Field | Type | Required |
| --- | --- | --- |
| `table_name` | string | yes |
| `database_name` | string or null | no |
| `min_queries` | integer | no |

### `GET /api/v1/recommendations/indexes`

Get Index Recommendations

- Auth: Bearer API key

Get index recommendations based on real system metrics

| Parameter | In | Required | Type | Default |
| --- | --- | --- | --- | --- |
| `hours_back` | query | no | integer | 24 |

### `GET /health`

Health

- Auth: public

Public health check (no API key needed).

### `GET /info`

Info

- Auth: Bearer API key

Protected build and configuration summary.

### `GET /ping`

Ping

- Auth: public

Public liveness check (no API key needed).

### `GET /system/status`

System Status

- Auth: Bearer API key

Protected system status summary.
