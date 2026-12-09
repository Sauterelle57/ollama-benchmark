"""Execute and evaluate generated JavaScript code."""

import json
import subprocess
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from ollama_benchmark.schemas import EvaluationRule


@dataclass
class JavaScriptExecutionResult:
    """Result of a JavaScript code evaluation."""

    passed: bool
    actual: list[Any]
    expected: list[Any]
    error: str | None
    execution_time_seconds: float
    failure_type: str | None = None


class JavaScriptExecutor:
    """Evaluate generated JavaScript code in an isolated environment."""

    @staticmethod
    def _prepare_workspace(
        workspace_dir: str | Path,
        response: str,
    ) -> Path:
        """Save generated JavaScript code in the workspace."""

        workspace_dir = Path(workspace_dir).resolve()
        workspace_dir.mkdir(parents=True, exist_ok=True)
        workspace_dir.chmod(0o755)

        solution_path = workspace_dir / "solution.js"
        solution_path.write_text(response, encoding="utf-8")
        solution_path.chmod(0o644)

        return solution_path

    @staticmethod
    def _prepare_test_runner(
        workspace_dir: str | Path,
        entrypoint: str,
        test_cases: list[dict],
    ) -> Path:
        """Generate a JavaScript test runner."""

        workspace_dir = Path(workspace_dir).resolve()

        normalized_cases = [
            case.model_dump()
            if hasattr(case, "model_dump")
            else case
            for case in test_cases
        ]

        runner_code = f"""
const {{ isDeepStrictEqual }} = require("node:util");

const ENTRYPOINT = {json.dumps(entrypoint)};
const TEST_CASES = {json.dumps(normalized_cases)};

const results = [];

try {{
    const solution = require("/workspace/solution.js");
    const fn = solution[ENTRYPOINT];

    if (typeof fn !== "function") {{
        throw new Error(
            `Entrypoint '${{ENTRYPOINT}}' is not an exported function.`
        );
    }}

    for (let index = 0; index < TEST_CASES.length; index++) {{
        const testCase = TEST_CASES[index];

        try {{
            const actual = fn(...testCase.input);
            const expected = testCase.expected_output
                ?? testCase.expected;

            results.push({{
                index,
                passed: isDeepStrictEqual(actual, expected),
                actual,
                expected,
                error: null
            }});
        }} catch (error) {{
            results.push({{
                index,
                passed: false,
                actual: null,
                expected: testCase.expected_output
                    ?? testCase.expected,
                error: error.stack || String(error)
            }});
        }}
    }}

    console.log(JSON.stringify({{
        results,
        fatal_error: null
    }}));

}} catch (error) {{
    console.log(JSON.stringify({{
        results,
        fatal_error: error.stack || String(error)
    }}));
}}
"""

        runner_path = workspace_dir / "test_runner.js"
        runner_path.write_text(runner_code, encoding="utf-8")
        runner_path.chmod(0o644)

        return runner_path

    @staticmethod
    def _run_container(
        workspace_dir: str | Path,
        timeout_seconds: int = 30,
        image: str = "node:22-slim",
    ) -> subprocess.CompletedProcess:
        """Execute the test runner in an isolated Docker container."""

        workspace_dir = Path(workspace_dir).resolve()

        if not workspace_dir.is_dir():
            raise FileNotFoundError(
                f"Workspace not found: {workspace_dir}"
            )

        container_name = f"javascript-benchmark-{uuid4().hex}"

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
            "node", "test_runner.js",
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
                f"JavaScript execution exceeded {timeout_seconds} seconds."
            ) from error

    @staticmethod
    def _parse_container_result(
        result: subprocess.CompletedProcess,
        execution_time_seconds: float,
    ) -> JavaScriptExecutionResult:
        """Parse the JSON output produced by the test runner."""

        if result.returncode != 0:
            return JavaScriptExecutionResult(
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
            return JavaScriptExecutionResult(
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
            return JavaScriptExecutionResult(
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

        return JavaScriptExecutionResult(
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
    ) -> JavaScriptExecutionResult:
        """Execute and evaluate generated JavaScript code in Docker."""

        if rule.method != "code_execution":
            raise ValueError(
                "Evaluation rule must use code_execution."
            )

        if rule.language != "javascript":
            raise NotImplementedError(
                f"Unsupported language: {rule.language}"
            )

        if not response.strip():
            raise ValueError("JavaScript response cannot be empty.")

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
            return JavaScriptExecutionResult(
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