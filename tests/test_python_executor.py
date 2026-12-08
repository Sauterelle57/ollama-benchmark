import subprocess

from ollama_benchmark.python_executor import PythonExecutor


def test_prepare_workspace(tmp_path):
    response = "def filter_even(numbers):\n    return [n for n in numbers if n % 2 == 0]\n"

    solution_path = PythonExecutor._prepare_workspace(
        workspace_dir=tmp_path / "workspace",
        response=response,
    )

    assert solution_path.exists()
    assert solution_path.name == "solution.py"
    assert solution_path.read_text(encoding="utf-8") == response


def test_prepare_test_runner(tmp_path):
    test_cases = [
        {
            "input": [[1, 2, 3, 4, 5, 6]],
            "expected": [2, 4, 6],
        }
    ]

    runner_path = PythonExecutor._prepare_test_runner(
        workspace_dir=tmp_path,
        entrypoint="filter_even",
        test_cases=test_cases,
    )

    assert runner_path.exists()
    assert runner_path.name == "test_runner.py"

    content = runner_path.read_text(encoding="utf-8")

    assert '"filter_even"' in content
    assert '"expected": [2, 4, 6]' in content


def test_run_container(tmp_path):
    PythonExecutor._prepare_workspace(
        workspace_dir=tmp_path,
        response=(
            "def filter_even(numbers):\n"
            "    return [n for n in numbers if n % 2 == 0]\n"
        ),
    )

    PythonExecutor._prepare_test_runner(
        workspace_dir=tmp_path,
        entrypoint="filter_even",
        test_cases=[
            {
                "input": [[1, 2, 3, 4]],
                "expected": [2, 4],
            }
        ],
    )

    result = PythonExecutor._run_container(
        workspace_dir=tmp_path,
    )

    assert result.returncode == 0
    assert '"passed": true' in result.stdout
    assert '"fatal_error": null' in result.stdout


def test_parse_container_result():
    result = subprocess.CompletedProcess(
        args=["docker", "run"],
        returncode=0,
        stdout=(
            '{"results": ['
            '{"index": 0, "passed": true, '
            '"actual": [2, 4], "expected": [2, 4], "error": null}'
            '], "fatal_error": null}'
        ),
        stderr="",
    )

    parsed = PythonExecutor._parse_container_result(
        result=result,
        execution_time_seconds=0.25,
    )

    assert parsed.passed is True
    assert parsed.actual == [[2, 4]]
    assert parsed.expected == [[2, 4]]
    assert parsed.error is None
    assert parsed.failure_type is None