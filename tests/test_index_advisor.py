"""Unit tests for the pure logic of the index advisor (no real server)."""

from app.recommendations.index_advisor import (
    QueryAnalysis,
    RealIndexAdvisor,
    TableAnalysis,
)


def make_advisor():
    return RealIndexAdvisor()


def make_query(**overrides):
    values = dict(
        query_text="SELECT * FROM orders WHERE orders.customer_id = 1042",
        execution_time=1500.0,
        rows_examined=20000,
        rows_returned=50,
        frequency=4,
        database_name="demo",
        tables=["orders"],
        where_columns=["customer_id"],
        join_columns=[],
        order_columns=[],
        group_columns=[],
        selectivity=0.0025,
        is_slow=True,
        is_inefficient=True,
        estimated_cost=1.0,
    )
    values.update(overrides)
    return QueryAnalysis(**values)


def test_extract_tables_and_where_columns():
    advisor = make_advisor()
    sql = (
        "SELECT * FROM orders JOIN customers ON orders.customer_id = customers.id "
        "WHERE orders.customer_id = 1042 AND orders.status = 'open'"
    )
    tables = set(advisor._extract_tables(sql))
    assert "orders" in tables and "customers" in tables
    where = set(advisor._extract_where_columns(sql))
    assert where == {"customer_id", "status"}


def test_safe_table_name_validation():
    advisor = make_advisor()
    assert advisor._is_safe_table_name("orders") is True
    assert advisor._is_safe_table_name("orders; DROP TABLE orders") is False
    assert advisor._is_safe_table_name("SELECT") is False
    assert advisor._is_safe_table_name(None) is False


def test_is_inefficient_flags_bad_patterns():
    advisor = make_advisor()
    assert advisor._is_inefficient("SELECT * FROM orders", 10.0, 100, 100) is True
    assert advisor._is_inefficient("SELECT id FROM orders WHERE id = 1", 10.0, 10, 1) is False


def test_index_lookup_helpers():
    advisor = make_advisor()
    existing = {"idx_customer": {"columns": ["customer_id", "status"]}}
    assert advisor._column_has_index("customer_id", existing) is True
    assert advisor._column_has_index("email", existing) is False
    assert advisor._combination_has_index(["customer_id"], existing) is True
    assert advisor._combination_has_index(["customer_id", "email"], existing) is False


def test_generate_where_recommendation_sql():
    advisor = make_advisor()
    analysis = TableAnalysis(
        table_name="orders",
        total_queries=3,
        total_executions=12,
        avg_execution_time=1500.0,
        slow_queries=[make_query()],
        inefficient_queries=[make_query()],
        where_patterns={"customer_id": 4},
        join_patterns={},
        order_patterns={},
        group_patterns={},
        existing_indexes={},
        table_size=None,
        row_count=1000,
    )
    recommendations = advisor._generate_where_recommendations(analysis)
    assert len(recommendations) == 1
    rec = recommendations[0]
    assert rec.table_name == "orders"
    assert rec.column_names == ["customer_id"]
    assert rec.sql_statement == "CREATE INDEX idx_orders_customer_id ON orders (customer_id)"
    assert 0 < rec.confidence_score <= 1
    assert rec.reasoning_steps


def test_generate_recommendations_from_metrics():
    advisor = make_advisor()
    result = advisor.generate_recommendations({
        "cpu": {"cpu_percent": 92},
        "memory": {"memory_percent": 50},
        "disk": {"disk_percent": 20},
        "slow_queries": 25,
        "connections": 10,
        "queries_per_second": 20,
    })
    types = {item["type"] for item in result["recommendations"]}
    assert result["total_count"] >= 1
    assert "query_optimization" in types
    assert result["metrics_used"]["cpu_usage"] == 92.0


def test_analyze_query_workload_on_sqlite_logs():
    advisor = make_advisor()
    result = advisor.analyze_query_workload(hours_back=24)
    assert result["status"] in ("success", "no_data")
    if result["status"] == "success":
        assert result["queries_analyzed"] >= 1
        assert isinstance(result["recommendations"], list)
        for rec in result["recommendations"]:
            assert rec.sql_statement.startswith("CREATE INDEX idx_")
            assert "DROP" not in rec.sql_statement.upper()
