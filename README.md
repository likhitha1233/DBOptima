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
| Resource predictor (`EnhancedResourcePredictor`) | Works and tested | Trained by `python -m app.ml.train`; evaluated with rolling-origin 1/6/24-hour folds; fixed seed |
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
            +--> ML: backend/app/ml/enhanced_predictor.py, forecast.py, anomaly_detector.py, train.py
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
SYNTHETIC rows, trains the predictor and writes the rolling-origin evaluation
to `reports/training_metrics.json`. Keep the same `API_KEYS` value in the shell
that runs command 4. Check it:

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

### Forecast evaluation (`python -m app.ml.train`)

The seeded `database_metrics` rows (`reports/training_metrics.json`) are 1009
rows with a 10-minute sampling interval. The sampling interval is read from the
timestamps (median gap), so 1, 6 and 24 hours are 6, 36 and 144 steps here. The
protocol is rolling-origin with 5 chronological folds and an expanding training
window: each fold trains on every row before its test block and scores every
forecast origin in the block.

A feature row at forecast origin `o` uses only values at indices `<= o`. It
contains, for the target and for the other metrics (`connections`,
`queries_per_second`, `slow_queries`), lags at 1, 2 and 24 hours and rolling
means over the previous 6 observations and 24 hours, plus sin/cos of the hour
and day of week of the target time. The target is the value at index `o + H`
(`H` = horizon steps), so no value at or after the target time is a feature.
`tests/test_ml.py::test_features_use_no_future_values` changes later rows and
checks that earlier feature rows do not change. The models use the project's
model types and settings: gradient boosting for `cpu_usage`, random forest for
`memory_usage`, ridge for `disk_usage` (40 features, `random_state=42`,
single-threaded random forest).

Models and baselines are scored on exactly the same rows in each fold.
Baselines: persistence (value at the origin), seasonal naive (value 24 hours
before the target) and moving average (mean of the previous 6 observations up
to the origin). Each fold gives MAE, RMSE, R2 and MASE; the tables show the
mean ± standard deviation over the 5 folds. MASE is the fold MAE divided by
the fold seasonal-naive MAE, so seasonal naive has MASE 1.000. At the 24-hour
horizon seasonal naive and persistence are the same value, because the target
time minus 24 hours is the origin.

R2 is `1 - SSE/SST` inside each fold. When a test block has little variance
(SST close to zero), R2 can become strongly negative even when MAE and RMSE
are small, so read MAE, RMSE and MASE next to R2.

The seed script ends its series at the fixed default end time
`2026-12-27T00:00:00`, and the training window ends at the newest stored row,
not at the clock time. A fresh clone with the default seed reproduces these
tables on any day. Pass `--end now` to `scripts/seed_demo_data.py` to end at
the current time. Fixed seeds and single-threaded random forest make reruns
identical (`test_two_seeded_runs_give_identical_training_metrics`).

<!-- BEGIN_FORECAST_TABLES -->
#### Horizon 1 hour

| Target | Method | MAE | RMSE | R2 | MASE |
| --- | --- | --- | --- | --- | --- |
| `cpu_usage` | model (gradient_boosting) | 2.035 ± 0.257 | 2.563 ± 0.310 | 0.949 ± 0.015 | 0.903 ± 0.064 |
| `cpu_usage` | persistence | 3.602 ± 0.092 | 4.344 ± 0.103 | 0.856 ± 0.012 | 1.608 ± 0.097 |
| `cpu_usage` | seasonal naive (24 h earlier) | 2.250 ± 0.185 | 2.878 ± 0.256 | 0.936 ± 0.014 | 1.000 ± 0.000 |
| `cpu_usage` | moving average (6) | 4.388 ± 0.077 | 5.144 ± 0.074 | 0.798 ± 0.010 | 1.964 ± 0.172 |
| `disk_usage` | model (ridge) | 0.188 ± 0.005 | 0.228 ± 0.008 | 0.707 ± 0.017 | 0.074 ± 0.002 |
| `disk_usage` | persistence | 0.236 ± 0.013 | 0.297 ± 0.020 | 0.502 ± 0.057 | 0.092 ± 0.006 |
| `disk_usage` | seasonal naive (24 h earlier) | 2.560 ± 0.033 | 2.575 ± 0.033 | -36.444 ± 2.227 | 1.000 ± 0.000 |
| `disk_usage` | moving average (6) | 0.206 ± 0.011 | 0.257 ± 0.011 | 0.627 ± 0.017 | 0.081 ± 0.005 |
| `memory_usage` | model (random_forest) | 0.973 ± 0.066 | 1.191 ± 0.086 | 0.673 ± 0.055 | 0.838 ± 0.055 |
| `memory_usage` | persistence | 1.421 ± 0.077 | 1.779 ± 0.110 | 0.271 ± 0.103 | 1.231 ± 0.160 |
| `memory_usage` | seasonal naive (24 h earlier) | 1.168 ± 0.120 | 1.474 ± 0.151 | 0.495 ± 0.116 | 1.000 ± 0.000 |
| `memory_usage` | moving average (6) | 1.552 ± 0.045 | 1.885 ± 0.056 | 0.186 ± 0.054 | 1.344 ± 0.155 |

#### Horizon 6 hours

| Target | Method | MAE | RMSE | R2 | MASE |
| --- | --- | --- | --- | --- | --- |
| `cpu_usage` | model (gradient_boosting) | 2.465 ± 0.861 | 3.148 ± 0.985 | 0.853 ± 0.159 | 0.950 ± 0.069 |
| `cpu_usage` | persistence | 15.809 ± 1.128 | 17.850 ± 1.025 | -2.462 ± 0.509 | 6.769 ± 1.969 |
| `cpu_usage` | seasonal naive (24 h earlier) | 2.627 ± 1.007 | 3.285 ± 1.154 | 0.834 ± 0.192 | 1.000 ± 0.000 |
| `cpu_usage` | moving average (6) | 16.571 ± 1.209 | 18.656 ± 1.108 | -2.778 ± 0.536 | 7.098 ± 2.072 |
| `disk_usage` | model (ridge) | 0.210 ± 0.021 | 0.255 ± 0.023 | 0.635 ± 0.084 | 0.082 ± 0.008 |
| `disk_usage` | persistence | 0.648 ± 0.014 | 0.702 ± 0.015 | -1.732 ± 0.304 | 0.253 ± 0.006 |
| `disk_usage` | seasonal naive (24 h earlier) | 2.565 ± 0.021 | 2.579 ± 0.020 | -35.899 ± 4.079 | 1.000 ± 0.000 |
| `disk_usage` | moving average (6) | 0.690 ± 0.011 | 0.721 ± 0.013 | -1.882 ± 0.278 | 0.269 ± 0.005 |
| `memory_usage` | model (random_forest) | 1.056 ± 0.127 | 1.300 ± 0.145 | 0.904 ± 0.023 | 0.885 ± 0.051 |
| `memory_usage` | persistence | 5.457 ± 0.092 | 6.136 ± 0.048 | -1.096 ± 0.075 | 4.619 ± 0.410 |
| `memory_usage` | seasonal naive (24 h earlier) | 1.190 ± 0.103 | 1.510 ± 0.135 | 0.872 ± 0.022 | 1.000 ± 0.000 |
| `memory_usage` | moving average (6) | 5.700 ± 0.105 | 6.387 ± 0.064 | -1.271 ± 0.074 | 4.822 ± 0.404 |

#### Horizon 24 hours

| Target | Method | MAE | RMSE | R2 | MASE |
| --- | --- | --- | --- | --- | --- |
| `cpu_usage` | model (gradient_boosting) | 3.183 ± 1.598 | 3.816 ± 1.594 | 0.627 ± 0.385 | 0.931 ± 0.105 |
| `cpu_usage` | persistence | 3.304 ± 1.350 | 4.038 ± 1.467 | 0.607 ± 0.381 | 1.000 ± 0.000 |
| `cpu_usage` | seasonal naive (24 h earlier) | 3.304 ± 1.350 | 4.038 ± 1.467 | 0.607 ± 0.381 | 1.000 ± 0.000 |
| `cpu_usage` | moving average (6) | 3.266 ± 1.376 | 3.866 ± 1.473 | 0.633 ± 0.361 | 0.987 ± 0.096 |
| `disk_usage` | model (ridge) | 0.350 ± 0.207 | 0.390 ± 0.202 | -0.142 ± 1.166 | 0.136 ± 0.081 |
| `disk_usage` | persistence | 2.588 ± 0.024 | 2.602 ± 0.025 | -37.801 ± 4.861 | 1.000 ± 0.000 |
| `disk_usage` | seasonal naive (24 h earlier) | 2.588 ± 0.024 | 2.602 ± 0.025 | -37.801 ± 4.861 | 1.000 ± 0.000 |
| `disk_usage` | moving average (6) | 2.633 ± 0.021 | 2.641 ± 0.021 | -38.996 ± 5.064 | 1.017 ± 0.002 |
| `memory_usage` | model (random_forest) | 0.949 ± 0.104 | 1.189 ± 0.118 | 0.743 ± 0.052 | 0.767 ± 0.083 |
| `memory_usage` | persistence | 1.244 ± 0.121 | 1.540 ± 0.138 | 0.563 ± 0.106 | 1.000 ± 0.000 |
| `memory_usage` | seasonal naive (24 h earlier) | 1.244 ± 0.121 | 1.540 ± 0.138 | 0.563 ± 0.106 | 1.000 ± 0.000 |
| `memory_usage` | moving average (6) | 1.100 ± 0.129 | 1.333 ± 0.140 | 0.678 ± 0.063 | 0.887 ± 0.092 |
<!-- END_FORECAST_TABLES -->

On this seeded data set the models beat the baselines on the reported folds:

- `cpu_usage` (gradient boosting): lower MAE and RMSE and higher R2 than
  persistence and moving average at all three horizons. It also beats seasonal
  naive on all three metrics at 1, 6 and 24 hours (for example at 1 hour MAE
  2.035 against 2.250, R2 0.949 against 0.936). MASE is below 1 at all
  horizons (0.903, 0.950, 0.931).
- `memory_usage` (random forest): lower MAE and RMSE and higher R2 than
  persistence, seasonal naive and moving average at all three horizons (for
  example at 24 hours MAE 0.949 against 1.244 for persistence/seasonal naive
  and 1.100 for moving average). MASE is below 1 at all horizons (0.838,
  0.885, 0.767).
- `disk_usage` (ridge): lower MAE and RMSE than all three baselines at all
  horizons (for example at 1 hour MAE 0.188 against 0.236 for persistence and
  0.206 for moving average). At 24 hours its mean R2 is -0.142 (folds: -2.273,
  0.739, -0.522, 0.617, 0.729) against -37.801 for persistence/seasonal naive
  and -38.996 for moving average: the mean R2 is negative because two folds
  have a near-flat test block, while MAE (0.350 against 2.588) and MASE (0.136)
  are much lower than the baselines. At 1 and 6 hours its R2 is 0.707 and
  0.635.

The tables are filled by `scripts/update_readme_tables.py`. If you change the
seed, features or folds, re-run training and the script, and check these
sentences again. `python -m app.ml.train` also trains and saves the live
predictor for the API with the same model types; the numbers above come from
the models fitted inside each evaluation fold, not from that saved file.

### Anomaly detector (`python scripts/evaluate_models.py`)

`python scripts/evaluate_models.py` also runs the same forecast protocol on a
720-hour hourly synthetic series (steps 1, 6, 24) and stores those results in
`reports/model_evaluation.json` under `forecast`; the README tables above use
the seeded database report, so there is one results table per horizon here.
The anomaly evaluation below is unchanged.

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

`pytest -q` runs 112 tests without external network access: route smoke tests on
SQLite with seeded rows, authentication (401/403/200, public routes,
`DISABLE_AUTH`, `TRUST_PROXY_HEADERS`, hashed keys, rate limiter), SQL
identifier validation and injection rejection, config defaults, predictor and
anomaly-detector tests, a test that features are unchanged when later values
change, a test that the rolling-origin report has 5 folds and all baselines with
finite MAE, RMSE, R2 and MASE, a test that the report has baseline rows for
every target and horizon, a test that two seeded and trained runs on fresh
SQLite files give identical metrics, and a Streamlit `AppTest` that starts a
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
- The predictor is evaluated on synthetic series only, with rolling-origin
  folds. Real workload accuracy is unknown.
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
