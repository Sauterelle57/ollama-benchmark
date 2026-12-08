"""Tests for SQLExecutor."""

import json

import pytest

from ollama_benchmark.schemas import EvaluationRule
from ollama_benchmark.sql_executor import SQLExecutor


@pytest.fixture
def sql_environment(tmp_path):
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()

    (fixture_dir / "schema.sql").write_text("""
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );

        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            total REAL NOT NULL
        );
    """)

    (fixture_dir / "data.sql").write_text("""
        INSERT INTO customers VALUES
            (1, 'Alice'),
            (2, 'Bob'),
            (3, 'Charlie');

        INSERT INTO orders VALUES
            (1, 1, 45.50),
            (2, 1, 30.00),
            (3, 2, 80.00),
            (4, 3, 25.00),
            (5, 3, 60.00);
    """)

    expected = [
        {"customer_id": 1, "name": "Alice", "order_count": 2},
        {"customer_id": 3, "name": "Charlie", "order_count": 2},
    ]

    (fixture_dir / "expected.json").write_text(
        json.dumps(expected)
    )

    rule = EvaluationRule(
        method="sql_execution",
        engine="sqlite",
        schema_file="schema.sql",
        data_file="data.sql",
        expected_file="expected.json",
        query_file="query.sql",
        order_matters=True,
        timeout_seconds=5,
    )

    return fixture_dir, tmp_path / "workspace", rule


def test_sql_execution_passes(sql_environment):
    fixture_dir, workspace, rule = sql_environment

    query = """
        SELECT
            c.id AS customer_id,
            c.name,
            COUNT(o.id) AS order_count
        FROM customers c
        JOIN orders o ON o.customer_id = c.id
        GROUP BY c.id, c.name
        HAVING COUNT(o.id) >= 2
        ORDER BY c.id ASC;
    """

    result = SQLExecutor().evaluate(
        rule, fixture_dir, workspace, query
    )

    assert result.passed is True
    assert result.error is None
    assert result.actual == result.expected
    assert result.execution_time_seconds >= 0


def test_sql_execution_fails_on_wrong_result(sql_environment):
    fixture_dir, workspace, rule = sql_environment

    query = "SELECT id AS customer_id, name, 1 AS order_count FROM customers"

    result = SQLExecutor().evaluate(
        rule, fixture_dir, workspace, query
    )

    assert result.passed is False
    assert result.error is not None


def test_sql_execution_rejects_write_operations(sql_environment):
    fixture_dir, workspace, rule = sql_environment

    query = "DELETE FROM customers"

    result = SQLExecutor().evaluate(
        rule, fixture_dir, workspace, query
    )

    assert result.passed is False
    assert result.error is not None


def test_sql_execution_rejects_empty_query(sql_environment):
    fixture_dir, workspace, rule = sql_environment

    with pytest.raises(ValueError, match="cannot be empty"):
        SQLExecutor().evaluate(
            rule, fixture_dir, workspace, "   "
        )


def test_sql_query_is_saved_in_workspace(sql_environment):
    fixture_dir, workspace, rule = sql_environment

    query = "SELECT id FROM customers"

    SQLExecutor().evaluate(
        rule, fixture_dir, workspace, query
    )

    saved_query = workspace / "query.sql"

    assert saved_query.exists()
    assert saved_query.read_text() == query


def test_sql_execution_ignores_order_when_configured(sql_environment):
    fixture_dir, workspace, rule = sql_environment

    rule.order_matters = False

    query = """
        SELECT
            c.id AS customer_id,
            c.name,
            COUNT(o.id) AS order_count
        FROM customers c
        JOIN orders o ON o.customer_id = c.id
        GROUP BY c.id, c.name
        HAVING COUNT(o.id) >= 2
        ORDER BY c.id DESC;
    """

    result = SQLExecutor().evaluate(
        rule, fixture_dir, workspace, query
    )

    assert result.passed is True

def test_sql_execution_detects_column_mismatch(sql_environment):
    fixture_dir, workspace, rule = sql_environment

    query = """
        SELECT
            c.id,
            c.name,
            COUNT(o.id) AS order_count
        FROM customers c
        JOIN orders o ON c.id = o.customer_id
        GROUP BY c.id
        HAVING COUNT(o.id) >= 2
        ORDER BY c.id;
    """

    result = SQLExecutor().evaluate(
        rule,
        fixture_dir,
        workspace,
        query,
    )

    assert result.passed is False
    assert result.failure_type == "schema_mismatch"
    assert "Column mismatch" in result.error