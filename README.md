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
| Resource predictor (`EnhancedResourcePredictor`) | Works and tested | Served by the API with the same leak-free features and model classes as the evaluation; horizon in hours (default 1); trained by `python -m app.ml.train`; fixed seed |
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
            +--> ML: backend/app/ml/features.py, enhanced_predictor.py, forecast.py, anomaly_detector.py, train.py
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
`reports/*.json`. The tables and the sentence directly above them are written
by `scripts/update_readme_tables.py`. All series in the reports are SYNTHETIC.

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
checks that earlier feature rows do not change. The features are built by
`backend/app/ml/features.py`, the same code the API predictor uses. The models
use the project's model types and settings: gradient boosting for
`cpu_usage`, random forest for `memory_usage`, ridge for `disk_usage`
(40 features, `random_state=42`, single-threaded random forest).

Models and baselines are scored on exactly the same rows in each fold.
Baselines: persistence (value at the origin), seasonal naive (value 24 hours
before the target), moving average (mean of the previous 6 observations up to
the origin), drift (value at the origin plus the average slope of the fold's
training window times the horizon steps) and seasonal naive + drift (seasonal
naive plus the same drift term). Each fold gives MAE, RMSE, R2 and MASE; the
tables show the mean ± standard deviation over the 5 folds. MASE is the fold
MAE divided by the fold seasonal-naive MAE, so seasonal naive has MASE 1.000.
At the 24-hour horizon seasonal naive and persistence are the same value,
because the target time minus 24 hours is the origin. The per-fold values for
every method and metric are stored in the reports under `fold_values`
(arrays of numbers only, one value per fold).

For every target and horizon the model is compared with the best baseline
(lowest mean MAE). The `Wins vs best baseline (MAE)` column gives the number of
folds where the model MAE is lower than that baseline's MAE. The verdict is
`beats` only when the model wins in at least 4 of 5 folds AND the mean per-fold
MAE gap (baseline minus model) is larger than the standard deviation of those
gaps; otherwise it is `comparable`.

R2 is `1 - SSE/SST` inside each fold. R2 on `disk_usage` is unstable: the disk
series is almost flat inside some fold test blocks, so a tiny fold variance
(SST close to zero) makes R2 swing far below zero even when MAE and RMSE are
small. Read the disk R2 together with MAE, RMSE and MASE.

The seed script ends its series at the fixed default end time
`2026-12-27T00:00:00`, and the training window ends at the newest stored row,
not at the clock time. A fresh clone with the default seed reproduces these
tables on any day. Pass `--end now` to `scripts/seed_demo_data.py` to end at
the current time. Fixed seeds and single-threaded random forest make reruns
identical (`test_two_seeded_runs_give_identical_training_metrics`).

<!-- BEGIN_FORECAST_TABLES -->
All series are SYNTHETIC (seeded generator with daily seasonality, trend and noise); the results show that the pipeline works, not how it performs on real databases.

#### Horizon 1 hour

| Target | Method | MAE | RMSE | R2 | MASE | Wins vs best baseline (MAE) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu_usage` | model (gradient_boosting) | 2.035 ± 0.257 | 2.563 ± 0.310 | 0.949 ± 0.015 | 0.903 ± 0.064 | 5/5 folds vs seasonal_naive_drift | beats |
| `cpu_usage` | persistence | 3.602 ± 0.092 | 4.344 ± 0.103 | 0.856 ± 0.012 | 1.608 ± 0.097 | - | - |
| `cpu_usage` | seasonal naive (24 h earlier) | 2.250 ± 0.185 | 2.878 ± 0.256 | 0.936 ± 0.014 | 1.000 ± 0.000 | - | - |
| `cpu_usage` | moving average (6) | 4.388 ± 0.077 | 5.144 ± 0.074 | 0.798 ± 0.010 | 1.964 ± 0.172 | - | - |
| `cpu_usage` | drift (training slope) | 3.674 ± 0.119 | 4.418 ± 0.129 | 0.851 ± 0.014 | 1.640 ± 0.096 | - | - |
| `cpu_usage` | seasonal naive + drift | 2.237 ± 0.181 | 2.856 ± 0.241 | 0.937 ± 0.014 | 0.994 ± 0.008 | - | - |
| `disk_usage` | model (ridge) | 0.188 ± 0.005 | 0.228 ± 0.008 | 0.707 ± 0.017 | 0.074 ± 0.002 | 5/5 folds vs moving_average | beats |
| `disk_usage` | persistence | 0.236 ± 0.013 | 0.297 ± 0.020 | 0.502 ± 0.057 | 0.092 ± 0.006 | - | - |
| `disk_usage` | seasonal naive (24 h earlier) | 2.560 ± 0.033 | 2.575 ± 0.033 | -36.444 ± 2.227 | 1.000 ± 0.000 | - | - |
| `disk_usage` | moving average (6) | 0.206 ± 0.011 | 0.257 ± 0.011 | 0.627 ± 0.017 | 0.081 ± 0.005 | - | - |
| `disk_usage` | drift (training slope) | 0.225 ± 0.014 | 0.276 ± 0.022 | 0.567 ± 0.062 | 0.088 ± 0.006 | - | - |
| `disk_usage` | seasonal naive + drift | 2.452 ± 0.033 | 2.468 ± 0.032 | -33.397 ± 2.091 | 0.958 ± 0.001 | - | - |
| `memory_usage` | model (random_forest) | 0.973 ± 0.066 | 1.191 ± 0.086 | 0.673 ± 0.055 | 0.838 ± 0.055 | 5/5 folds vs seasonal_naive_drift | beats |
| `memory_usage` | persistence | 1.421 ± 0.077 | 1.779 ± 0.110 | 0.271 ± 0.103 | 1.231 ± 0.160 | - | - |
| `memory_usage` | seasonal naive (24 h earlier) | 1.168 ± 0.120 | 1.474 ± 0.151 | 0.495 ± 0.116 | 1.000 ± 0.000 | - | - |
| `memory_usage` | moving average (6) | 1.552 ± 0.045 | 1.885 ± 0.056 | 0.186 ± 0.054 | 1.344 ± 0.155 | - | - |
| `memory_usage` | drift (training slope) | 1.423 ± 0.077 | 1.780 ± 0.110 | 0.271 ± 0.104 | 1.232 ± 0.159 | - | - |
| `memory_usage` | seasonal naive + drift | 1.164 ± 0.116 | 1.469 ± 0.145 | 0.499 ± 0.111 | 0.997 ± 0.005 | - | - |

#### Horizon 6 hours

| Target | Method | MAE | RMSE | R2 | MASE | Wins vs best baseline (MAE) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu_usage` | model (gradient_boosting) | 2.465 ± 0.861 | 3.148 ± 0.985 | 0.853 ± 0.159 | 0.950 ± 0.069 | 3/5 folds vs seasonal_naive_drift | comparable |
| `cpu_usage` | persistence | 15.809 ± 1.128 | 17.850 ± 1.025 | -2.462 ± 0.509 | 6.769 ± 1.969 | - | - |
| `cpu_usage` | seasonal naive (24 h earlier) | 2.627 ± 1.007 | 3.285 ± 1.154 | 0.834 ± 0.192 | 1.000 ± 0.000 | - | - |
| `cpu_usage` | moving average (6) | 16.571 ± 1.209 | 18.656 ± 1.108 | -2.778 ± 0.536 | 7.098 ± 2.072 | - | - |
| `cpu_usage` | drift (training slope) | 16.557 ± 1.129 | 18.563 ± 1.050 | -2.757 ± 0.636 | 7.093 ± 2.107 | - | - |
| `cpu_usage` | seasonal naive + drift | 2.560 ± 0.817 | 3.216 ± 0.892 | 0.853 ± 0.147 | 0.993 ± 0.069 | - | - |
| `disk_usage` | model (ridge) | 0.210 ± 0.021 | 0.255 ± 0.023 | 0.635 ± 0.084 | 0.082 ± 0.008 | 4/5 folds vs drift | comparable |
| `disk_usage` | persistence | 0.648 ± 0.014 | 0.702 ± 0.015 | -1.732 ± 0.304 | 0.253 ± 0.006 | - | - |
| `disk_usage` | seasonal naive (24 h earlier) | 2.565 ± 0.021 | 2.579 ± 0.020 | -35.899 ± 4.079 | 1.000 ± 0.000 | - | - |
| `disk_usage` | moving average (6) | 0.690 ± 0.011 | 0.721 ± 0.013 | -1.882 ± 0.278 | 0.269 ± 0.005 | - | - |
| `disk_usage` | drift (training slope) | 0.222 ± 0.014 | 0.276 ± 0.012 | 0.579 ± 0.053 | 0.087 ± 0.006 | - | - |
| `disk_usage` | seasonal naive + drift | 1.918 ± 0.026 | 1.938 ± 0.025 | -19.818 ± 2.227 | 0.748 ± 0.005 | - | - |
| `memory_usage` | model (random_forest) | 1.056 ± 0.127 | 1.300 ± 0.145 | 0.904 ± 0.023 | 0.885 ± 0.051 | 5/5 folds vs seasonal_naive_drift | beats |
| `memory_usage` | persistence | 5.457 ± 0.092 | 6.136 ± 0.048 | -1.096 ± 0.075 | 4.619 ± 0.410 | - | - |
| `memory_usage` | seasonal naive (24 h earlier) | 1.190 ± 0.103 | 1.510 ± 0.135 | 0.872 ± 0.022 | 1.000 ± 0.000 | - | - |
| `memory_usage` | moving average (6) | 5.700 ± 0.105 | 6.387 ± 0.064 | -1.271 ± 0.074 | 4.822 ± 0.404 | - | - |
| `memory_usage` | drift (training slope) | 5.428 ± 0.117 | 6.090 ± 0.088 | -1.066 ± 0.105 | 4.594 ± 0.419 | - | - |
| `memory_usage` | seasonal naive + drift | 1.171 ± 0.104 | 1.486 ± 0.122 | 0.876 ± 0.021 | 0.984 ± 0.029 | - | - |

#### Horizon 24 hours

| Target | Method | MAE | RMSE | R2 | MASE | Wins vs best baseline (MAE) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu_usage` | model (gradient_boosting) | 3.183 ± 1.598 | 3.816 ± 1.594 | 0.627 ± 0.385 | 0.931 ± 0.105 | 3/5 folds vs moving_average | comparable |
| `cpu_usage` | persistence | 3.304 ± 1.350 | 4.038 ± 1.467 | 0.607 ± 0.381 | 1.000 ± 0.000 | - | - |
| `cpu_usage` | seasonal naive (24 h earlier) | 3.304 ± 1.350 | 4.038 ± 1.467 | 0.607 ± 0.381 | 1.000 ± 0.000 | - | - |
| `cpu_usage` | moving average (6) | 3.266 ± 1.376 | 3.866 ± 1.473 | 0.633 ± 0.361 | 0.987 ± 0.096 | - | - |
| `cpu_usage` | drift (training slope) | 5.052 ± 1.711 | 5.826 ± 1.872 | 0.273 ± 0.674 | 1.628 ± 0.529 | - | - |
| `cpu_usage` | seasonal naive + drift | 5.052 ± 1.711 | 5.826 ± 1.872 | 0.273 ± 0.674 | 1.628 ± 0.529 | - | - |
| `disk_usage` | model (ridge) | 0.350 ± 0.207 | 0.390 ± 0.202 | -0.142 ± 1.166 | 0.136 ± 0.081 | 2/5 folds vs drift | comparable |
| `disk_usage` | persistence | 2.588 ± 0.024 | 2.602 ± 0.025 | -37.801 ± 4.861 | 1.000 ± 0.000 | - | - |
| `disk_usage` | seasonal naive (24 h earlier) | 2.588 ± 0.024 | 2.602 ± 0.025 | -37.801 ± 4.861 | 1.000 ± 0.000 | - | - |
| `disk_usage` | moving average (6) | 2.633 ± 0.021 | 2.641 ± 0.021 | -38.996 ± 5.064 | 1.017 ± 0.002 | - | - |
| `disk_usage` | drift (training slope) | 0.211 ± 0.011 | 0.264 ± 0.014 | 0.599 ± 0.063 | 0.082 ± 0.004 | - | - |
| `disk_usage` | seasonal naive + drift | 0.211 ± 0.011 | 0.264 ± 0.014 | 0.599 ± 0.063 | 0.082 ± 0.004 | - | - |
| `memory_usage` | model (random_forest) | 0.949 ± 0.104 | 1.189 ± 0.118 | 0.743 ± 0.052 | 0.767 ± 0.083 | 5/5 folds vs moving_average | beats |
| `memory_usage` | persistence | 1.244 ± 0.121 | 1.540 ± 0.138 | 0.563 ± 0.106 | 1.000 ± 0.000 | - | - |
| `memory_usage` | seasonal naive (24 h earlier) | 1.244 ± 0.121 | 1.540 ± 0.138 | 0.563 ± 0.106 | 1.000 ± 0.000 | - | - |
| `memory_usage` | moving average (6) | 1.100 ± 0.129 | 1.333 ± 0.140 | 0.678 ± 0.063 | 0.887 ± 0.092 | - | - |
| `memory_usage` | drift (training slope) | 1.191 ± 0.075 | 1.481 ± 0.074 | 0.603 ± 0.052 | 0.964 ± 0.087 | - | - |
| `memory_usage` | seasonal naive + drift | 1.191 ± 0.075 | 1.481 ± 0.074 | 0.603 ± 0.052 | 0.964 ± 0.087 | - | - |
<!-- END_FORECAST_TABLES -->

On this seeded data set, with the rule above:

- `memory_usage` (random forest) beats the best baseline at 1, 6 and 24 hours
  (5/5 folds at every horizon).
- `cpu_usage` (gradient boosting) beats the best baseline at 1 hour (5/5 folds
  against seasonal naive + drift, mean MAE gap +0.202 ± 0.152). At 6 hours
  (3/5 folds, gap +0.096 ± 0.154 against seasonal naive + drift) and at 24
  hours (3/5 folds, gap +0.083 ± 0.367 against moving average) it is
  comparable.
- `disk_usage` (ridge) beats the best baseline at 1 hour (5/5 folds against
  moving average, gap +0.018 ± 0.008). At 6 hours it wins in 4/5 folds against
  drift but the mean gap (+0.012) is smaller than its std (0.018), so it is
  comparable. At 24 hours it is comparable with 2/5 folds and a negative mean
  gap (-0.139 ± 0.215 against drift, which has the lower mean MAE: 0.211
  against 0.350). Its mean R2 at 24 hours is negative (-0.142) because some
  fold test blocks are almost flat, while its MAE and MASE (0.136) are much
  lower than those of persistence and seasonal naive.

The tables and these verdicts come from `reports/training_metrics.json` via
`scripts/update_readme_tables.py`. If you change the seed, features or folds,
re-run training and the scripts, and check the prose sentences again.

**What the API serves.** The API serves `EnhancedResourcePredictor`
(`backend/app/ml/enhanced_predictor.py`). Its features come from the same
leak-free feature module as the evaluation (`backend/app/ml/features.py`,
`build_features`, 40 past-only features), and its estimators are created by
the same method (`_new_model` with the same `model_configs`: gradient boosting
for `cpu_usage`, random forest for `memory_usage`, ridge for `disk_usage`).
The horizon in hours is a parameter (default 1). `python -m app.ml.train`
trains and saves the default-horizon models. `GET /api/v1/predictions` passes
`hours_ahead` (default 1) as the horizon; the first request for a new horizon
fits models on demand from the stored rows and caches them in memory. The
numbers in the tables come from the per-fold models fitted inside the
evaluation folds (same features, model classes and settings), not from the
saved model files.

### Anomaly detector (`python scripts/evaluate_models.py`)

`python scripts/evaluate_models.py` also runs the same forecast protocol on a
720-hour hourly synthetic series (steps 1, 6, 24), with the same six methods,
per-fold values and win rule, and stores those results in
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

`pytest -q` runs 114 tests without external network access: route smoke tests on
SQLite with seeded rows, authentication (401/403/200, public routes,
`DISABLE_AUTH`, `TRUST_PROXY_HEADERS`, hashed keys, rate limiter), SQL
identifier validation and injection rejection, config defaults, predictor and
anomaly-detector tests, a test that the served predictor uses the same feature
columns and model classes as the evaluation, a test that the horizon parameter
is used, a test that features are unchanged when later values change, a test
that the drift slope is the average slope of the training window, a test that
the rolling-origin report has 5 folds and all baselines with finite MAE, RMSE,
R2 and MASE, a test that the report has per-fold values and win/verdict fields
for every target and horizon, a test that two seeded and trained runs on fresh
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
- Only the default 1-hour models are saved by `python -m app.ml.train`. A
  request for another horizon fits models on demand and caches them in memory,
  so its first call is slower.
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
