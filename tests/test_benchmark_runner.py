from unittest.mock import MagicMock

import pytest

from ollama_benchmark.benchmark_runner import BenchmarkRunner
from ollama_benchmark.result_schemas import PerformanceData


def test_runner_initialization():
    runner = BenchmarkRunner(
        dataset_path="datasets/benchmark.yaml",
        output_dir="results/raw",
    )

    assert runner.dataset_path.name == "benchmark.yaml"
    assert runner.output_dir.name == "raw"
    assert runner.benchmark is None
    assert runner.experiment_id is None


def test_load_benchmark():
    runner = BenchmarkRunner(
        dataset_path="datasets/benchmark.yaml",
    )

    benchmark = runner.load()

    assert benchmark.benchmark.id == "ollama-model-benchmark"
    assert len(benchmark.datasets) == 4


def test_get_repetitions():
    runner = BenchmarkRunner(
        dataset_path="datasets/benchmark.yaml",
    )

    repetitions = runner.get_repetitions()

    assert repetitions == {
        "performance": 3,
        "quality": 1,
    }


def test_build_run_result_parses_python_code():
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    dataset = runner.benchmark.datasets[0]
    test = dataset.tests[0]
    rule = test.evaluation[0]

    evaluation_result = MagicMock(
        passed=True,
        failure_type=None,
        error=None,
        actual=[[2, 4]],
        expected=[[2, 4]],
        execution_time_seconds=0.1,
    )

    performance = PerformanceData(
        generation_tokens_per_second=100.0,
    )

    raw_response = """```python
def filter_even(numbers):
    return [n for n in numbers if n % 2 == 0]
```"""

    result = runner.build_run_result(
        model="gemma4:latest",
        model_digest="test-digest",
        experiment_id=runner.create_experiment(),
        dataset=dataset,
        test=test,
        rule=rule,
        raw_response=raw_response,
        evaluation_result=evaluation_result,
        performance=performance,
        system_summary={},
    )

    assert result.response.raw == raw_response
    assert result.response.parsed.startswith("def filter_even")
    assert "```" not in result.response.parsed
    assert result.evaluation.passed is True


def test_build_run_result_parses_javascript_code():
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    dataset = next(
        item for item in runner.benchmark.datasets
        if item.id == "javascript"
    )
    test = dataset.tests[0]
    rule = test.evaluation[0]

    raw_response = """```javascript
function removeDuplicates(values) {
    return [...new Set(values)];
}
module.exports = { removeDuplicates };
```"""

    evaluation_result = MagicMock(
        passed=True,
        failure_type=None,
        error=None,
        actual=[[1, 2, 3]],
        expected=[[1, 2, 3]],
        execution_time_seconds=0.1,
    )

    result = runner.build_run_result(
        model="gemma4:latest",
        model_digest="test-digest",
        experiment_id=runner.create_experiment(),
        dataset=dataset,
        test=test,
        rule=rule,
        raw_response=raw_response,
        evaluation_result=evaluation_result,
        performance=PerformanceData(
            generation_tokens_per_second=100.0,
        ),
        system_summary={},
    )

    assert result.response.raw == raw_response
    assert result.response.parsed.startswith("function removeDuplicates")
    assert "```" not in result.response.parsed
    assert result.evaluation.passed is True


def test_build_run_result_parses_sql():
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    dataset = next(
        item for item in runner.benchmark.datasets
        if item.id == "sql"
    )
    test = dataset.tests[0]
    rule = test.evaluation[0]

    raw_response = """```sql
SELECT customer_id, COUNT(*) AS order_count
FROM orders
GROUP BY customer_id;
```"""

    evaluation_result = MagicMock(
        passed=True,
        failure_type=None,
        error=None,
        actual=[],
        expected=[],
        execution_time_seconds=0.1,
    )

    result = runner.build_run_result(
        model="gemma4:latest",
        model_digest="test-digest",
        experiment_id=runner.create_experiment(),
        dataset=dataset,
        test=test,
        rule=rule,
        raw_response=raw_response,
        evaluation_result=evaluation_result,
        performance=PerformanceData(),
        system_summary={},
    )

    assert result.response.parsed.startswith("SELECT")
    assert "```" not in result.response.parsed
    assert result.evaluation.passed is True


def test_run_orchestrates_models():
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    runner.run_model = MagicMock()

    models = [
        "gemma4:latest",
        "qwen3.5:9b",
    ]

    experiment_id = runner.run(models)

    assert experiment_id is not None
    assert runner.experiment_id == experiment_id

    assert runner.run_model.call_count == 2

    calls = runner.run_model.call_args_list

    assert calls[0].args[0] == "gemma4:latest"
    assert calls[1].args[0] == "qwen3.5:9b"

    assert all(
        call.args[1] == experiment_id
        for call in calls
    )


def test_evaluation_error_does_not_crash_result_creation():
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    dataset = runner.benchmark.datasets[0]
    test = dataset.tests[0]
    rule = test.evaluation[0]

    evaluation_result = MagicMock(
        passed=False,
        failure_type="execution_error",
        error="Docker execution failed.",
        actual=[],
        expected=[],
        execution_time_seconds=0.1,
    )

    result = runner.build_run_result(
        model="gemma4:latest",
        model_digest="test-digest",
        experiment_id=runner.create_experiment(),
        dataset=dataset,
        test=test,
        rule=rule,
        raw_response="def filter_even(numbers): return []",
        evaluation_result=evaluation_result,
        performance=PerformanceData(),
        system_summary={},
    )

    assert result.evaluation.passed is False
    assert result.evaluation.failure_type == "execution_error"
    assert result.evaluation.error == "Docker execution failed."


def test_evaluation_error_does_not_interrupt_next_evaluation():
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    rule = runner.benchmark.datasets[0].tests[0].evaluation[0]

    successful_result = MagicMock(
        passed=True,
        failure_type=None,
        error=None,
        actual=[[2, 4]],
        expected=[[2, 4]],
        execution_time_seconds=0.1,
    )

    runner.evaluation_dispatcher = MagicMock()

    runner.evaluation_dispatcher.evaluate.side_effect = [
        RuntimeError("Docker execution failed."),
        successful_result,
    ]

    dataset_dir = runner.dataset_path.resolve().parent

    first_result = runner._evaluate_rule(
        rule=rule,
        dataset_dir=dataset_dir,
        response="invalid code",
    )

    second_result = runner._evaluate_rule(
        rule=rule,
        dataset_dir=dataset_dir,
        response="valid code",
    )

    assert first_result.passed is False
    assert first_result.failure_type == "evaluation_error"

    assert second_result.passed is True
    assert runner.evaluation_dispatcher.evaluate.call_count == 2


def test_run_continues_when_model_fails():
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    runner.run_model = MagicMock(
        side_effect=[
            RuntimeError("Ollama connection failed."),
            None,
        ]
    )

    models = [
        "gemma4:latest",
        "qwen3.5:9b",
    ]

    experiment_id = runner.run(models)

    assert experiment_id is not None
    assert runner.run_model.call_count == 2

    calls = runner.run_model.call_args_list

    assert calls[0].args[0] == "gemma4:latest"
    assert calls[1].args[0] == "qwen3.5:9b"


def test_summarize_performance_calculates_token_rates():
    runner = BenchmarkRunner("datasets/benchmark.yaml")

    results = [
        {
            "total_duration": 2_000_000_000,
            "load_duration": 500_000_000,
            "prompt_eval_duration": 500_000_000,
            "eval_duration": 1_000_000_000,
            "prompt_eval_count": 100,
            "eval_count": 50,
        },
        {
            "total_duration": 2_000_000_000,
            "load_duration": 0,
            "prompt_eval_duration": 500_000_000,
            "eval_duration": 1_000_000_000,
            "prompt_eval_count": 100,
            "eval_count": 50,
        },
    ]

    result = runner.summarize_performance(results)

    assert result.prompt_tokens_per_second == 200
    assert result.generation_tokens_per_second == 50
    assert result.total_tokens_per_second == 75


def test_summarize_performance_handles_zero_durations():
    runner = BenchmarkRunner("datasets/benchmark.yaml")

    results = [
        {
            "total_duration": 0,
            "prompt_eval_duration": 0,
            "eval_duration": 0,
            "prompt_eval_count": 0,
            "eval_count": 0,
        }
    ]

    result = runner.summarize_performance(results)

    assert result.prompt_tokens_per_second is None
    assert result.generation_tokens_per_second is None
    assert result.total_tokens_per_second is None


def test_performance_data_stores_cold_load_duration():
    performance = PerformanceData(
        cold_load_duration_ns=2_500_000_000,
        load_duration_ns=0,
        generation_tokens_per_second=150.0,
    )

    assert performance.cold_load_duration_ns == 2_500_000_000
    assert performance.load_duration_ns == 0


@pytest.mark.parametrize(
    ("raw_response", "expected_error"),
    [
        (
            '{"src/add.ts": "export function add() { return 1; }"}',
            "Unexpected generated files:",
        ),
        (
            "{}",
            "Missing generated files:",
        ),
    ],
)
def test_build_run_result_classifies_contract_violations(
    raw_response,
    expected_error,
):
    runner = BenchmarkRunner("datasets/benchmark.yaml")
    runner.load()

    dataset = next(
        item for item in runner.benchmark.datasets
        if item.id == "typescript"
    )
    test = dataset.tests[0]
    rule = test.evaluation[0]

    evaluation_result = MagicMock(
        passed=True,
        failure_type=None,
        error=None,
        actual=[],
        expected=[],
        execution_time_seconds=0.1,
    )

    result = runner.build_run_result(
        model="gpt-oss:20b",
        model_digest="test-digest",
        experiment_id=runner.create_experiment(),
        dataset=dataset,
        test=test,
        rule=rule,
        raw_response=raw_response,
        evaluation_result=evaluation_result,
        performance=PerformanceData(),
        system_summary={},
    )

    assert result.evaluation.passed is False
    print("ERROR:", result.evaluation.error)
    assert result.evaluation.failure_type == "contract_violation"
    assert result.evaluation.error.startswith(expected_error)
    assert result.response.parse_error.startswith(expected_error)
    assert result.response.parsed is None


