"""Tests for benchmark Pydantic schemas."""

import pytest
from pydantic import ValidationError

from ollama_benchmark.schemas import EvaluationRule


def test_valid_react_evaluation():
    rule = EvaluationRule(
        method="unit_tests",
        runtime="node",
        project_template="fixtures/react/counter",
        generated_files=["src/Counter.tsx"],
        test_command="npx vitest run",
    )

    assert rule.method == "unit_tests"
    assert rule.runtime == "node"


def test_valid_sql_evaluation():
    rule = EvaluationRule(
        method="sql_execution",
        engine="sqlite",
        schema_file="fixtures/sql/customers/schema.sql",
        data_file="fixtures/sql/customers/data.sql",
        expected_file="fixtures/sql/customers/expected.json",
        query_file="fixtures/sql/customers/query.sql",
    )

    assert rule.method == "sql_execution"
    assert rule.engine == "sqlite"


def test_sql_execution_requires_query_file():
    with pytest.raises(ValidationError):
        EvaluationRule(
            method="sql_execution",
            engine="sqlite",
            schema_file="schema.sql",
            data_file="data.sql",
            expected_file="expected.json",
        )


def test_unit_tests_requires_project_template():
    with pytest.raises(ValidationError):
        EvaluationRule(
            method="unit_tests",
            runtime="node",
            generated_files=["src/Counter.tsx"],
            test_command="npx vitest run",
        )


def test_sql_execution_requires_schema_file():
    with pytest.raises(ValidationError):
        EvaluationRule(
            method="sql_execution",
            engine="sqlite",
            data_file="fixtures/sql/customers/data.sql",
            expected_file="fixtures/sql/customers/expected.json",
        )


def test_code_execution_requires_test_cases():
    with pytest.raises(ValidationError):
        EvaluationRule(
            method="code_execution",
            language="python",
            entrypoint="filter_even",
        )


def test_code_execution_requires_entrypoint():
    with pytest.raises(ValidationError):
        EvaluationRule(
            method="code_execution",
            language="python",
            test_cases=[
                {
                    "input": [[1, 2, 3]],
                    "expected_output": [2],
                }
            ],
        )


def test_unknown_evaluation_method():
    with pytest.raises(ValidationError):
        EvaluationRule(method="unknown")


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        EvaluationRule(
            method="human",
            unknown_field="invalid",
        )


def test_valid_javascript_code_execution():
    rule = EvaluationRule(
        method="code_execution",
        language="javascript",
        entrypoint="removeDuplicates",
        test_cases=[
            {
                "input": [[1, 2, 2, 3]],
                "expected_output": [1, 2, 3],
            }
        ],
    )

    assert rule.language == "javascript"