"""Route smoke tests on SQLite with seeded synthetic rows."""

import pytest

PROTECTED_GET_ROUTES = [
    "/api/v1/metrics",
    "/api/v1/metrics/history",
    "/api/v1/metrics/summary",
    "/api/v1/metrics/last-records",
    "/api/v1/queries/slow",
    "/api/v1/queries/analysis",
    "/api/v1/queries/insights",
    "/api/v1/queries/top",
    "/api/v1/predictions",
    "/api/v1/predictions/history",
    "/api/v1/enhanced/metrics/history",
    "/api/v1/anomaly/status",
    "/api/v1/recommendations/indexes",
    "/api/v1/indexes/existing",
    "/api/v1/indexes/utilization",
    "/api/v1/dashboard/summary",
    "/api/v1/pipeline/run",
    "/info",
    "/system/status",
]


@pytest.mark.parametrize("path", PROTECTED_GET_ROUTES)
def test_protected_get_routes_return_200(client, auth_headers, path):
    response = client.get(path, headers=auth_headers)
    assert response.status_code == 200, f"{path}: {response.text[:300]}"
    assert isinstance(response.json(), dict)


def test_monitoring_start_post(client, auth_headers):
    response = client.post("/api/v1/monitoring/start", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_metrics_history_returns_rows(client, auth_headers):
    body = client.get("/api/v1/metrics/history?hours=48", headers=auth_headers).json()
    assert body["status"] == "success"
    assert body["count"] > 0
    assert "timestamp" in body["data"][0]


def test_metrics_summary_has_cpu_block(client, auth_headers):
    body = client.get("/api/v1/metrics/summary?hours=48", headers=auth_headers).json()
    assert body["status"] == "success"
    assert "cpu" in body["data"]
    assert body["data"]["sample_count"] > 0


def test_slow_queries_are_marked_slow(client, auth_headers):
    body = client.get("/api/v1/queries/slow?hours=48", headers=auth_headers).json()
    assert body["status"] == "success"
    assert body["count"] > 0
    assert all(q["execution_time"] >= 500 for q in body["data"])


def test_recommendations_indexes_returns_list(client, auth_headers):
    body = client.get("/api/v1/recommendations/indexes", headers=auth_headers).json()
    assert body["status"] == "success"
    assert isinstance(body["data"], list)
    assert len(body["data"]) >= 1
    assert "type" in body["data"][0] and "reason" in body["data"][0]


def test_predictions_use_predicted_usage(client, auth_headers):
    body = client.get("/api/v1/predictions", headers=auth_headers).json()
    assert body["status"] == "success"
    assert body["data"]["prediction_horizon"] == 1
    predictions = body["data"]["predictions"]
    for resource in ("cpu_usage", "memory_usage", "disk_usage"):
        entry = predictions[resource]
        assert isinstance(entry["predicted_usage"], float)
        assert "predicted" not in entry
        assert 0.0 <= entry["confidence"] <= 1.0
        assert entry["prediction_horizon"] == 1


def test_explain_query_returns_plan(client, auth_headers):
    response = client.post(
        "/api/v1/queries/explain",
        json={"query": "SELECT * FROM database_metrics WHERE cpu_usage > 10"},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["execution_plan"]["dialect"] == "sqlite"
    assert len(data["execution_plan"]["plan"]) >= 1
    assert isinstance(data["optimizations"], list) and data["optimizations"]


def test_explain_rejects_non_select(client, auth_headers):
    response = client.post(
        "/api/v1/queries/explain",
        json={"query": "DELETE FROM database_metrics"},
        headers=auth_headers,
    )
    assert response.status_code in (400, 422)


def test_recommendations_analyze_returns_shape(client, auth_headers):
    response = client.post(
        "/api/v1/recommendations/analyze",
        json={"table_name": "orders", "database_name": "demo", "min_queries": 1},
        headers=auth_headers,
    )
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["table_name"] == "orders"
    assert "recommendations" in data


def test_indexes_existing_lists_tables(client, auth_headers):
    body = client.get("/api/v1/indexes/existing", headers=auth_headers).json()
    assert body["status"] == "success"
    assert "database_metrics" in body["data"]["indexes"]


def test_index_utilization_is_honest_on_sqlite(client, auth_headers):
    body = client.get("/api/v1/indexes/utilization", headers=auth_headers).json()
    assert body["status"] == "success"
    assert body["data"]["supported"] is False


def test_dashboard_summary_has_predictions_and_query_stats(client, auth_headers):
    body = client.get("/api/v1/dashboard/summary", headers=auth_headers).json()
    assert body["status"] == "success"
    data = body["data"]
    assert "cpu_usage" in data["predictions"]
    assert "total_queries_today" in data["query_stats"]
