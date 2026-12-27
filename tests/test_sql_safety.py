"""SQL identifier validation and injection rejection tests."""

import pytest

from app.api.routes import _explain_plan, _indexes_by_table
from app.api.schemas import (
    IndexAnalysisRequest,
    validate_database_name,
    validate_table_name,
)
from app.core.database import (
    get_table_schema,
    get_valid_table_names,
    is_valid_identifier,
    validate_identifier,
)

BAD_IDENTIFIERS = [
    "users; DROP TABLE users",
    "users --",
    "users/*x*/",
    "1users",
    "",
    "a b",
    "users)",
    "users'",
    'users"',
    "naïve",
    "users\nDROP",
    None,
]


@pytest.mark.parametrize("name", BAD_IDENTIFIERS)
def test_bad_identifiers_are_rejected(name):
    assert is_valid_identifier(name) is False
    with pytest.raises(ValueError):
        validate_identifier(name)


@pytest.mark.parametrize("name", ["users", "_tmp", "table_1", "DatabaseMetrics"])
def test_good_identifiers_are_accepted(name):
    assert is_valid_identifier(name) is True
    assert validate_identifier(name) == name


def test_get_table_schema_rejects_injection():
    with pytest.raises(ValueError):
        get_table_schema("database_metrics; DROP TABLE database_metrics")


def test_get_table_schema_returns_columns():
    schema = get_table_schema("database_metrics")
    names = [column["name"] for column in schema["columns"]]
    assert "cpu_usage" in names and "timestamp" in names


def test_get_valid_table_names_lists_known_tables():
    tables = get_valid_table_names()
    assert "database_metrics" in tables
    assert "query_logs" in tables


def test_schema_table_name_validator_rejects_injection():
    with pytest.raises(ValueError):
        validate_table_name("orders; DROP TABLE orders")
    assert validate_table_name("orders") == "orders"


def test_schema_database_name_validator():
    assert validate_database_name(None) is None
    assert validate_database_name("demo_db-1") == "demo_db-1"
    with pytest.raises(ValueError):
        validate_database_name("demo; DROP TABLE x")


def test_index_analysis_request_rejects_injection():
    with pytest.raises(ValueError):
        IndexAnalysisRequest(table_name="orders; DROP TABLE orders")


def test_explain_plan_only_accepts_single_select():
    with pytest.raises(ValueError):
        _explain_plan("SELECT 1; DROP TABLE database_metrics")
    with pytest.raises(ValueError):
        _explain_plan("PRAGMA table_info(database_metrics)")
    with pytest.raises(ValueError):
        _explain_plan("   ")


def test_explain_plan_works_for_select():
    plan = _explain_plan("SELECT id FROM database_metrics WHERE id = 1")
    assert plan["dialect"] == "sqlite"
    assert isinstance(plan["plan"], list) and plan["plan"]


def test_explain_route_rejects_injection(client, auth_headers):
    response = client.post(
        "/api/v1/queries/explain",
        json={"query": "SELECT 1; DROP TABLE database_metrics"},
        headers=auth_headers,
    )
    assert response.status_code in (400, 422)


def test_indexes_by_table_skips_unsafe_names():
    indexes = _indexes_by_table()
    assert indexes
    assert all(is_valid_identifier(table) for table in indexes)
