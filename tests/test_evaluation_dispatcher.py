from unittest.mock import MagicMock

import pytest

from ollama_benchmark.evaluation_dispatcher import EvaluationDispatcher
from ollama_benchmark.schemas import EvaluationRule


def test_sql_execution_is_dispatched():
    dispatcher = EvaluationDispatcher()
    dispatcher.sql_executor = MagicMock()

    rule = EvaluationRule(
        method="sql_execution",
        language="sql",
        engine="sqlite",
        schema_file="schema.sql",
        data_file="data.sql",
        expected_file="expected.json",
        query_file="query.sql",
    )

    dispatcher.evaluate(
        rule=rule,
        dataset_dir="datasets/fixtures/sql/customers",
        workspace_dir="/tmp/benchmark",
        response="SELECT * FROM customers;",
    )

    dispatcher.sql_executor.evaluate.assert_called_once_with(
        rule=rule,
        dataset_dir="datasets/fixtures/sql/customers",
        workspace_dir="/tmp/benchmark",
        query="SELECT * FROM customers;",
    )


def test_unsupported_method_raises_error():
    dispatcher = EvaluationDispatcher()

    rule = EvaluationRule(
        method="human",
    )

    with pytest.raises(
        NotImplementedError,
        match="Evaluation method not implemented: human",
    ):
        dispatcher.evaluate(
            rule=rule,
            dataset_dir=".",
            workspace_dir="/tmp/benchmark",
            response="Hello",
        )