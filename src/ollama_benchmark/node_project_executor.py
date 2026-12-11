"""Execute and evaluate generated Node.js projects."""

import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from uuid import uuid4

from ollama_benchmark.response_parser import ResponseParser
from ollama_benchmark.schemas import EvaluationRule


@dataclass
class NodeProjectExecutionResult:
    """Result of a Node.js project evaluation."""

    passed: bool
    actual: dict
    expected: str
    error: str | None
    execution_time_seconds: float
    failure_type: str | None = None


class NodeProjectExecutor:
    """Evaluate generated Node.js projects in Docker."""

    def __init__(
        self,
        image: str = "ollama-benchmark-node:22-typescript",
    ):
        self.image = image

    @staticmethod
    def _resolve_template(
        dataset_dir: str | Path,
        project_template: str,
    ) -> Path:
        """Resolve a project template inside the dataset directory."""

        dataset_dir = Path(dataset_dir).resolve()
        template = (dataset_dir / project_template).resolve()

        if not template.is_relative_to(dataset_dir):
            raise ValueError("Project template must be inside dataset_dir.")

        if not template.is_dir():
            raise FileNotFoundError(
                f"Project template not found: {template}"
            )

        return template

    @staticmethod
    def _prepare_workspace(
        template_dir: Path,
        workspace_dir: Path,
        response: str,
        generated_files: list[str],
    ) -> None:
        """Copy the template and write generated files safely."""

        workspace_dir = workspace_dir.resolve()
        shutil.copytree(
            template_dir,
            workspace_dir,
            dirs_exist_ok=True,
        )

        workspace_dir.chmod(0o755)

        files = ResponseParser.parse_files(
            response=response,
            allowed_files=generated_files,
        )

        for relative_path, content in files.items():
            path = PurePosixPath(relative_path)

            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in relative_path
            ):
                raise ValueError(
                    f"Invalid generated file path: {relative_path}"
                )

            target = workspace_dir.joinpath(*path.parts)

            if not target.resolve().is_relative_to(workspace_dir):
                raise ValueError(
                    f"Generated file escapes workspace: {relative_path}"
                )

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            target.chmod(0o644)

    def _run_container(
        self,
        workspace_dir: Path,
        test_command: str,
        timeout_seconds: int,
    ) -> subprocess.CompletedProcess:
        """Run the project inside an isolated Docker container."""

        container_name = f"node-benchmark-{uuid4().hex}"

        script = (
            "cp -R /input/. /workspace/ && "
            "ln -s /opt/benchmark/node_modules "
            "/workspace/node_modules && "
            f"cd /workspace && {test_command}"
        )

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
            "--memory", "512m",
            "--cpus", "1",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=32m",
            "--tmpfs",
            "/workspace:rw,nosuid,nodev,size=64m,uid=65532,gid=65532",
            "--mount",
            f"type=bind,src={workspace_dir},dst=/input,readonly",
            "--workdir", "/workspace",
            "--env", "CI=1",
            self.image,
            "sh", "-c", script,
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
                f"Node.js execution exceeded {timeout_seconds} seconds."
            ) from error

    def evaluate(
        self,
        rule: EvaluationRule,
        dataset_dir: str | Path,
        workspace_dir: str | Path,
        response: str,
    ) -> NodeProjectExecutionResult:
        """Evaluate a generated Node.js project."""

        if rule.method != "unit_tests" or rule.runtime != "node":
            raise ValueError(
                "Evaluation rule must use unit_tests with runtime=node."
            )

        if not response.strip():
            raise ValueError("Node.js project response cannot be empty.")

        start = time.perf_counter()

        template_dir = self._resolve_template(
            dataset_dir=dataset_dir,
            project_template=rule.project_template,
        )

        workspace_dir = Path(workspace_dir).resolve()

        self._prepare_workspace(
            template_dir=template_dir,
            workspace_dir=workspace_dir,
            response=response,
            generated_files=rule.generated_files,
        )

        try:
            result = self._run_container(
                workspace_dir=workspace_dir,
                test_command=rule.test_command,
                timeout_seconds=rule.timeout_seconds,
            )

        except TimeoutError as error:
            return NodeProjectExecutionResult(
                passed=False,
                actual={},
                expected="All project tests and type checks must pass.",
                error=str(error),
                execution_time_seconds=time.perf_counter() - start,
                failure_type="timeout",
            )

        execution_time = time.perf_counter() - start

        actual = {
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
            "returncode": result.returncode,
        }

        passed = result.returncode == 0

        return NodeProjectExecutionResult(
            passed=passed,
            actual=actual,
            expected="All project tests and type checks must pass.",
            error=None if passed else (
                result.stderr.strip()
                or result.stdout.strip()
                or "Node.js project evaluation failed."
            ),
            execution_time_seconds=execution_time,
            failure_type=None if passed else "assertion_error",
        )