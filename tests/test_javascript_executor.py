import subprocess

from ollama_benchmark.javascript_executor import JavaScriptExecutor
from ollama_benchmark.schemas import EvaluationRule


def test_prepare_workspace(tmp_path):
    response = (
        "function removeDuplicates(values) {\n"
        "    return [...new Set(values)];\n"
        "}\n"
        "module.exports = { removeDuplicates };\n"
    )

    solution_path = JavaScriptExecutor._prepare_workspace(
        workspace_dir=tmp_path / "workspace",
        response=response,
    )

    assert solution_path.exists()
    assert solution_path.name == "solution.js"
    assert solution_path.read_text(encoding="utf-8") == response


def test_prepare_test_runner(tmp_path):
    test_cases = [
        {
            "input": [[1, 2, 2, 3]],
            "expected_output": [1, 2, 3],
        }
    ]

    runner_path = JavaScriptExecutor._prepare_test_runner(
        workspace_dir=tmp_path,
        entrypoint="removeDuplicates",
        test_cases=test_cases,
    )

    assert runner_path.exists()
    assert runner_path.name == "test_runner.js"

    content = runner_path.read_text(encoding="utf-8")

    assert '"removeDuplicates"' in content
    assert '"expected_output": [1, 2, 3]' in content
    assert "isDeepStrictEqual" in content


def test_parse_container_result():
    result = subprocess.CompletedProcess(
        args=["docker", "run"],
        returncode=0,
        stdout=(
            '{"results": ['
            '{"index": 0, "passed": true, '
            '"actual": [1, 2, 3], '
            '"expected": [1, 2, 3], "error": null}'
            '], "fatal_error": null}'
        ),
        stderr="",
    )

    parsed = JavaScriptExecutor._parse_container_result(
        result=result,
        execution_time_seconds=0.25,
    )

    assert parsed.passed is True
    assert parsed.actual == [[1, 2, 3]]
    assert parsed.expected == [[1, 2, 3]]
    assert parsed.error is None
    assert parsed.failure_type is None


def test_evaluate_with_docker(tmp_path):
    rule = EvaluationRule(
        method="code_execution",
        language="javascript",
        entrypoint="removeDuplicates",
        test_cases=[
            {
                "input": [[1, 2, 2, 3]],
                "expected_output": [1, 2, 3],
            },
            {
                "input": [[5, 5, 5]],
                "expected_output": [5],
            },
        ],
    )

    response = """
function removeDuplicates(values) {
    return [...new Set(values)];
}

module.exports = { removeDuplicates };
"""

    result = JavaScriptExecutor().evaluate(
        rule=rule,
        dataset_dir=tmp_path,
        workspace_dir=tmp_path / "workspace",
        response=response,
    )

    assert result.passed is True
    assert result.actual == [[1, 2, 3], [5]]
    assert result.expected == [[1, 2, 3], [5]]
    assert result.error is None
    assert result.failure_type is None
    assert result.execution_time_seconds > 0