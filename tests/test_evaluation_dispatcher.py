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

def test_javascript_execution_is_dispatched():
    dispatcher = EvaluationDispatcher()
    dispatcher.javascript_executor = MagicMock()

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

    response = """```javascript
function removeDuplicates(values) {
    return [...new Set(values)];
}
module.exports = { removeDuplicates };
```"""

    dispatcher.evaluate(
        rule=rule,
        dataset_dir="datasets",
        workspace_dir="/tmp/benchmark",
        response=response,
    )

    dispatcher.javascript_executor.evaluate.assert_called_once_with(
        rule=rule,
        dataset_dir="datasets",
        workspace_dir="/tmp/benchmark",
        response=(
            "function removeDuplicates(values) {\n"
            "    return [...new Set(values)];\n"
            "}\n"
            "module.exports = { removeDuplicates };"
        ),
    )