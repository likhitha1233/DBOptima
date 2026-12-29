# DBOptima

DBOptima is a small database performance monitoring demo. It has a FastAPI
backend that stores metrics in SQLite, a scikit-learn predictor for CPU, memory
and disk usage, an anomaly detector, a rule-based index advisor and a Streamlit
dashboard.

**Read this first:** the demo data is synthetic. SQLite is the only database
path that is tested. The models are evaluated on synthetic series only, not on
production traffic. This is a learning and demo project, not a production
service.

## Status

| Part | Status | Notes |
| --- | --- | --- |
| FastAPI API (`uvicorn app.main:app`) | Works and tested | 27 routes; pytest smoke tests cover every route group on SQLite |
| API-key authentication | Works and tested | Bearer key on all routes except `/`, `/ping`, `/health`, `/api/v1/ping`, `/api/v1/health`; fail closed by default |
| SQLite storage | Works and tested | Default database (`DB_NAME=dbms_demo.db`); a temporary SQLite file is used in tests |
| Synthetic demo seed | Works and tested | `scripts/seed_demo_data.py` fills `database_metrics` and `query_logs`; fixed default end time so runs repeat |
| Resource predictor (`EnhancedResourcePredictor`) | Works and tested | Trained by `python -m app.ml.train`; chronological holdout; fixed seed |
| Anomaly detector (`RealTimeAnomalyDetector`) | Works, quality is weak | Runs and is tested, but it flags many false alarms on the test series (see table) |
| Streamlit dashboard | Works and tested with AppTest | Sends the API key from `DBOPTIMA_API_KEY` or the sidebar; not reviewed in a browser |
| Rule-based recommendations (`/api/v1/recommendations/indexes`) | Works and tested | Uses the current system metrics |
| Log-based index advisor (`index_advisor.py`) | Partly works, not benchmarked | Pure parsing and rule logic is unit tested; SQL targets MySQL/PostgreSQL and was not run on a real server. No index speedup benchmark was made |
| PostgreSQL and MySQL | Not tested | URLs are built from environment variables; no real server was used |
| Redis cache and Redis rate limiter | Removed | An in-memory rate limiter is used instead |
| Background metric collector | Off by default, not tested | Enable with `ENABLE_BACKGROUND_COLLECTION=true` |
| Docker and dev container | Removed | They could not be tested |

## Architecture

```
Browser / curl            Streamlit dashboard (frontend/dashboard/app.py)
      |                            |
      +-------- HTTP + Bearer ------+
                   |
            FastAPI app (backend/app/main.py)
            |   /api/v1 routes: backend/app/api/routes.py, routes_extra.py
            |   auth, rate limit, headers: backend/app/core/security.py
            |   config: backend/app/core/config.py (environment variables)
            |
            +--> SQLite (SQLAlchemy models: backend/app/models/)
            |       database_metrics, query_logs, index_recommendations,
            |       performance_predictions, users
            |
            +--> Monitoring: backend/app/monitoring/db_monitor.py (psutil + SQLite)
            +--> Query analysis: backend/app/analysis/query_analyzer.py
            +--> ML: backend/app/ml/enhanced_predictor.py, anomaly_detector.py, train.py
            +--> Index advice: backend/app/recommendations/index_advisor.py
```

`app/__init__.py` at the repository root extends the package search path to
`backend/app`, so commands run from the repository root (`import app.main`,
`uvicorn app.main:app`, `python -m app.ml.train`, pytest) without an install
step. There is no `pyproject.toml`; the source stays under `backend/app` and the
package name stays `app`. Importing `app.main` opens no database and trains no
model. The database and models are prepared inside the FastAPI lifespan or on
first use.

## Quickstart (4 commands)

Requirements: Python 3.12 and a shell. Run from the repository root.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
export API_KEYS=$(python -c "import secrets; print(secrets.token_urlsafe(32))") && export DBOPTIMA_API_KEY="$API_KEYS" && python scripts/seed_demo_data.py --reset && python -m app.ml.train
uvicorn app.main:app --port 8000
```

Command 3 generates an API key, fills the local SQLite file `dbms_demo.db` with
SYNTHETIC rows, trains the predictor and writes `reports/training_metrics.json`.
Keep the same `API_KEYS` value in the shell that runs command 4. Check it:

```bash
curl http://127.0.0.1:8000/health
curl -H "Authorization: Bearer $API_KEYS" http://127.0.0.1:8000/api/v1/metrics
```

Optional dashboard, in a second terminal (install its requirements once):

```bash
pip install -r frontend/dashboard/requirements.txt
DBOPTIMA_API_URL=http://127.0.0.1:8000/api/v1 DBOPTIMA_API_KEY="$API_KEYS" streamlit run frontend/dashboard/app.py
```

Instead of exporting variables you can copy `.env.example` to `.env` and edit it.
`DISABLE_AUTH=true` turns authentication off for local development only.

## ML results

All numbers below come from commands in this repository and are stored in
`reports/*.json`. The tables are written by `scripts/update_readme_tables.py`.
Both data sets are SYNTHETIC.

### Training (`python -m app.ml.train`)

Trains `EnhancedResourcePredictor` on the seeded `database_metrics` rows
(`reports/training_metrics.json`). Split: first 80% of rows for training, last
20% for testing, in time order, no shuffling, `random_state=42`. Lag and
rolling features use only earlier rows, and each target never uses a feature
that contains its own current value. Each target is also compared with two
baselines on the same test rows: persistence (the previous actual value) and a
moving average of the previous 6 actual values. Both baselines use only earlier
rows, so they are known at prediction time.

The seed script ends its series at the fixed default end time
`2026-12-27T00:00:00`, and the training window ends at the newest stored row,
not at the clock time. A fresh clone with the default seed therefore reproduces
the table below on any day. Pass `--end now` to `scripts/seed_demo_data.py` to
end at the current time, or an ISO time such as `--end 2026-01-31T00:00:00`.

R2 is `1 - SSE/SST` on the test rows. If the test rows have almost no variance
(SST is close to zero), R2 can become strongly negative even when MAE and RMSE
are small, so read MAE and RMSE next to R2.

<!-- BEGIN_TRAINING_TABLE -->
| Target | Method | Train R2 | Test R2 | Test MAE | Test RMSE | Train rows | Test rows |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu_usage` | model (gradient_boosting) | 1.000 | 0.906 | 2.152 | 2.787 | 807 | 202 |
| `cpu_usage` | persistence (previous value) | - | 0.899 | 2.292 | 2.888 | - | 202 |
| `cpu_usage` | moving average (6) | - | 0.924 | 2.056 | 2.499 | - | 202 |
| `disk_usage` | model (ridge) | 0.998 | 0.161 | 0.870 | 0.987 | 807 | 202 |
| `disk_usage` | persistence (previous value) | - | 0.922 | 0.243 | 0.300 | - | 202 |
| `disk_usage` | moving average (6) | - | 0.955 | 0.185 | 0.229 | - | 202 |
| `memory_usage` | model (random_forest) | 0.986 | 0.885 | 1.125 | 1.451 | 807 | 202 |
| `memory_usage` | persistence (previous value) | - | 0.913 | 1.012 | 1.265 | - | 202 |
| `memory_usage` | moving average (6) | - | 0.927 | 0.939 | 1.156 | - | 202 |
<!-- END_TRAINING_TABLE -->

On this seeded data set the baselines are strong, and two of the three models
lose to them:

- `cpu_usage`: the gradient boosting model beats persistence on all three
  metrics, but it is worse than the moving-average baseline on all three
  (test R2 0.906 against 0.924, MAE 2.152 against 2.056, RMSE 2.787 against
  2.499).
- `disk_usage`: the ridge model loses to persistence and to the moving average
  on all three metrics. Its train R2 is 0.998, but its test R2 is 0.161 against
  0.922 for persistence and 0.955 for the moving average. It fits the training
  rows and does not generalize.
- `memory_usage`: the random forest model loses to persistence and to the
  moving average on all three metrics (test R2 0.885 against 0.913 and 0.927).

The tables in this README are filled by `scripts/update_readme_tables.py`. If
you change the seed or the split, re-run training and then the script, and
check these sentences again.

### Evaluation on a seeded series (`python scripts/evaluate_models.py`)

A 720-hour synthetic series with daily and weekly seasonality, a linear trend
and Gaussian noise (`reports/model_evaluation.json`). The project's own
predictor is trained on the first 576 hours and scored on the last 144 hours.
Baselines use the same test rows: persistence is the previous actual value; the
moving average is the mean of the previous 6 actual values.

<!-- BEGIN_EVALUATION_TABLE -->
| Target | Method | MAE | RMSE | R2 |
| --- | --- | --- | --- | --- |
| `cpu_usage` | enhanced_predictor (gradient_boosting) | 1.978 | 2.446 | 0.972 |
| `cpu_usage` | persistence | 3.801 | 4.445 | 0.909 |
| `cpu_usage` | moving average (6) | 10.782 | 12.149 | 0.317 |
| `memory_usage` | enhanced_predictor (random_forest) | 1.239 | 1.551 | 0.932 |
| `memory_usage` | persistence | 1.928 | 2.323 | 0.848 |
| `memory_usage` | moving average (6) | 4.443 | 5.137 | 0.255 |
| `disk_usage` | enhanced_predictor (ridge) | 0.152 | 0.194 | 0.950 |
| `disk_usage` | persistence | 0.196 | 0.251 | 0.915 |
| `disk_usage` | moving average (6) | 0.175 | 0.221 | 0.934 |
<!-- END_EVALUATION_TABLE -->

On this series the predictor has lower MAE and RMSE and a higher R2 than both
baselines for all three targets.

### Anomaly detector (`python scripts/evaluate_models.py`)

`RealTimeAnomalyDetector` is trained on clean CPU values and then fed the test
part of the series in order. Twelve spikes of +35 percentage points are
injected; the table counts how well the detector flags them.

<!-- BEGIN_ANOMALY_TABLE -->
| Metric | Injected | TP | FP | FN | TN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu_usage` | 12 | 8 | 16 | 4 | 116 | 0.333 | 0.667 | 0.444 |
<!-- END_ANOMALY_TABLE -->

The detector catches most spikes but also raises false alarms on normal hours,
so its precision is low. Treat it as a demo of the method, not as a tuned
detector.

## API

The route table comes from `docs/API.md`, which is generated from the app's
OpenAPI schema (`scripts/export_openapi.py`). Full parameters and request bodies
are in `docs/API.md`. Interactive docs are at `/docs` when the server runs.

<!-- BEGIN_ROUTES_TABLE -->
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
<!-- END_ROUTES_TABLE -->

Errors use FastAPI's `{"detail": ...}` shape: 401 for a missing key, 403 for an
invalid key, 422 for invalid input, 400 or 422 for a rejected SQL statement in
`POST /api/v1/queries/explain`, 500 for an unexpected server error. Rate limits
are 60 requests per minute, 1000 per hour and 10000 per day per API key or
client IP (`DISABLE_RATE_LIMIT=true` turns them off). `X-Forwarded-For` is
ignored for rate limiting unless `TRUST_PROXY_HEADERS=true`.

## Configuration

Every setting comes from one environment variable; see `.env.example`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `DB_TYPE` | `sqlite` | `sqlite`, `postgresql` (not tested) or `mysql` (not tested) |
| `DB_NAME` | `dbms_demo.db` | SQLite file name, or database name for a server database |
| `DB_HOST`, `DB_PORT`, `DB_USERNAME`, `DB_PASSWORD` | - | Server database connection; required for PostgreSQL/MySQL (there is no silent fallback to SQLite) |
| `API_KEYS` | empty | Comma-separated API keys; the API rejects protected routes when no key is configured |
| `API_KEY_1`..`API_KEY_9` | empty | Extra named API keys |
| `DISABLE_AUTH` | `false` | Development only: `true` turns authentication off |
| `DISABLE_RATE_LIMIT` | `false` | Development only: `true` turns rate limits off |
| `TRUST_PROXY_HEADERS` | `false` | Trust `X-Forwarded-For` only behind a trusted proxy |
| `CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Explicit list; no wildcard |
| `CORS_ALLOW_CREDENTIALS` | `false` | Allow credentials from those origins |
| `CORS_ALLOW_METHODS`, `CORS_ALLOW_HEADERS` | explicit lists | See `.env.example` |
| `MODELS_DIR` | `models` | Folder for trained model files |
| `ENABLE_BACKGROUND_COLLECTION` | `false` | Start the background collector in the lifespan |
| `DBOPTIMA_API_URL` | `http://127.0.0.1:8000/api/v1` | Dashboard: API base URL |
| `DBOPTIMA_API_KEY` | empty | Dashboard: Bearer key (or type it in the sidebar) |

## Tests and checks

```bash
ruff check --select F821,F811,E9 .
pytest -q
```

`pytest -q` runs 107 tests without external network access: route smoke tests on
SQLite with seeded rows, authentication (401/403/200, public routes,
`DISABLE_AUTH`, `TRUST_PROXY_HEADERS`, hashed keys, rate limiter), SQL
identifier validation and injection rejection, config defaults, predictor and
anomaly-detector tests, a test that two seeded and trained runs on fresh
SQLite files give identical metrics, a test that the training report has
baseline rows for every target, and a Streamlit `AppTest` that starts a
local uvicorn server and checks that the dashboard sends
`Authorization: Bearer`. The same two commands run in GitHub Actions
(`.github/workflows/ci.yml`, Python 3.12).

To regenerate the docs and README tables after changing routes or models:

```bash
python scripts/export_openapi.py
python scripts/update_readme_tables.py
```

## Limitations

- All demo data is synthetic. `scripts/seed_demo_data.py` and
  `scripts/evaluate_models.py` generate it with formulas, fixed seeds and noise.
- Only SQLite is verified. PostgreSQL and MySQL URLs are built but were never
  connected to a real server.
- The predictor is evaluated on one synthetic series. Real workload accuracy is
  unknown.
- The anomaly detector has low precision on the test series (see table above).
- The log-based index advisor is written for MySQL/PostgreSQL and is only unit
  tested; it was not benchmarked on a real server. SQLite has no index usage
  counters, so `/api/v1/indexes/utilization` reports `supported: false`.
- The dashboard was checked with Streamlit's `AppTest`, not by a person looking
  at it in a browser.
- The background collector and automatic 24-hour retraining are implemented but
  not exercised against a long-running real database.
- Docker and dev container files were removed because they could not be tested.

## License

MIT. Copyright (c) 2026 likhitha1233. See `LICENSE`.
