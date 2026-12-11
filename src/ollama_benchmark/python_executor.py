"""Execute and evaluate generated Python code."""

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from ollama_benchmark.schemas import EvaluationRule


@dataclass
class PythonExecutionResult:
    """Result of a Python code evaluation."""

    passed: bool
    actual: list[Any]
    expected: list[Any]
    error: str | None
    execution_time_seconds: float
    failure_type: str | None = None


class PythonExecutor:
    """Evaluate generated Python code in an isolated environment."""

    @staticmethod
    def _prepare_workspace(
        workspace_dir: str | Path,
        response: str,
    ) -> Path:
        """Save generated Python code in the workspace."""

        workspace_dir = Path(workspace_dir).resolve()
        workspace_dir.mkdir(parents=True, exist_ok=True)
        workspace_dir.chmod(0o755)

        solution_path = workspace_dir / "solution.py"
        solution_path.write_text(response, encoding="utf-8")
        solution_path.chmod(0o644)

        return solution_path

    @staticmethod
    def _prepare_test_runner(
        workspace_dir: str | Path,
        entrypoint: str,
        test_cases: list[dict],
    ) -> Path:
        """Generate a test runner script."""

        workspace_dir = Path(workspace_dir).resolve()
        workspace_dir.chmod(0o755)

        runner_code = '''
import importlib.util
import json
import traceback

results = []

try:
    solution_path = "/workspace/solution.py"

    spec = importlib.util.spec_from_file_location(
        "solution", solution_path
    )
    solution = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solution)

    function = getattr(solution, ENTRYPOINT)

    test_cases = TEST_CASES

    for index, case in enumerate(test_cases):
        try:
            actual = function(*case["input"])
            expected = case.get("expected_output", case.get("expected"))

            # Normalize both values to JSON-compatible structures.
            actual_normalized = json.loads(json.dumps(actual, default=repr))
            expected_normalized = json.loads(json.dumps(expected, default=repr))

            results.append({
                "index": index,
                "passed": actual_normalized == expected_normalized,
                "actual": actual_normalized,
                "expected": expected_normalized,
                "error": None,
            })

        except Exception:
            results.append({
                "index": index,
                "passed": False,
                "actual": None,
                "expected": case.get("expected_output", case.get("expected")),
                "error": traceback.format_exc(),
            })

    output = {
        "results": results,
        "fatal_error": None,
    }

except Exception:
    output = {
        "results": results,
        "fatal_error": traceback.format_exc(),
    }

print(json.dumps(output, default=repr))
'''.replace(
            "ENTRYPOINT",
            json.dumps(entrypoint),
        ).replace(
            "TEST_CASES",
            json.dumps([
                case.model_dump() if hasattr(case, "model_dump") else case
                for case in test_cases
            ]),
        )

        runner_path = workspace_dir / "test_runner.py"
        runner_path.write_text(runner_code, encoding="utf-8")
        runner_path.chmod(0o644)

        return runner_path


    @staticmethod
    def _run_container(
        workspace_dir: str | Path,
        timeout_seconds: int = 30,
        image: str = "python:3.12-slim",
    ) -> subprocess.CompletedProcess:
        """Execute the test runner in an isolated Docker container."""

        workspace_dir = Path(workspace_dir).resolve()

        if not workspace_dir.is_dir():
            raise FileNotFoundError(
                f"Workspace not found: {workspace_dir}"
            )

        container_name = f"python-benchmark-{uuid4().hex}"

        command = [
            "docker", "run",
            "--rm",
            "--name", container_name,
            "--network", "none",
            "--read-only",
            "--user", "65532:65532",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", "64",
            "--memory", "256m",
            "--cpus", "1",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m",
            "--mount",
            f"type=bind,src={workspace_dir},dst=/workspace,readonly",
            "--workdir", "/workspace",
            image,
            "python", "test_runner.py",
        ]

        try:
            return subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )

        except subprocess.TimeoutExpired as error:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )

            raise TimeoutError(
                f"Python execution exceeded {timeout_seconds} seconds."
            ) from error

    @staticmethod
    def _parse_container_result(
        result: subprocess.CompletedProcess,
        execution_time_seconds: float,
    ) -> PythonExecutionResult:
        """Parse the JSON output produced by the test runner."""

        if result.returncode != 0:
            return PythonExecutionResult(
                passed=False,
                actual=[],
                expected=[],
                error=result.stderr.strip() or "Docker execution failed.",
                execution_time_seconds=execution_time_seconds,
                failure_type="execution_error",
            )

        try:
            output = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            return PythonExecutionResult(
                passed=False,
                actual=[],
                expected=[],
                error=f"Invalid test runner output: {error}",
                execution_time_seconds=execution_time_seconds,
                failure_type="invalid_output",
            )

        test_results = output.get("results", [])
        fatal_error = output.get("fatal_error")

        actual = [test.get("actual") for test in test_results]
        expected = [test.get("expected") for test in test_results]

        if fatal_error:
            return PythonExecutionResult(
                passed=False,
                actual=actual,
                expected=expected,
                error=fatal_error,
                execution_time_seconds=execution_time_seconds,
                failure_type="execution_error",
            )

        passed = (
            bool(test_results)
            and all(test.get("passed", False) for test in test_results)
        )

        errors = [
            test["error"]
            for test in test_results
            if test.get("error")
        ]

        return PythonExecutionResult(
            passed=passed,
            actual=actual,
            expected=expected,
            error=None if passed else (
                "\n".join(errors) or "One or more test cases failed."
            ),
            execution_time_seconds=execution_time_seconds,
            failure_type=None if passed else "assertion_error",
        )


    def evaluate(
        self,
        rule: EvaluationRule,
        dataset_dir: str | Path,
        workspace_dir: str | Path,
        response: str,
    ) -> PythonExecutionResult:
        """Execute and evaluate generated Python code in Docker."""

        if rule.method != "code_execution":
            raise ValueError(
                "Evaluation rule must use code_execution."
            )

        if rule.language != "python":
            raise NotImplementedError(
                f"Unsupported language: {rule.language}"
            )

        if not response.strip():
            raise ValueError("Python response cannot be empty.")

        start = time.perf_counter()

        workspace_dir = Path(workspace_dir).resolve()

        self._prepare_workspace(
            workspace_dir=workspace_dir,
            response=response,
        )

        self._prepare_test_runner(
            workspace_dir=workspace_dir,
            entrypoint=rule.entrypoint,
            test_cases=rule.test_cases,
        )

        try:
            container_result = self._run_container(
                workspace_dir=workspace_dir,
                timeout_seconds=rule.timeout_seconds,
            )

        except TimeoutError as error:
            return PythonExecutionResult(
                passed=False,
                actual=[],
                expected=[
                    case.expected_output for case in rule.test_cases
                ],
                error=str(error),
                execution_time_seconds=time.perf_counter() - start,
                failure_type="timeout",
            )

        return self._parse_container_result(
            result=container_result,
            execution_time_seconds=time.perf_counter() - start,
        )