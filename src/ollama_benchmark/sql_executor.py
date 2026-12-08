"""Execute and evaluate generated SQL queries."""

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from ollama_benchmark.schemas import EvaluationRule


@dataclass
class SQLExecutionResult:
    """Result of a SQL evaluation."""

    passed: bool
    actual: list[dict]
    expected: list[dict]
    error: str | None
    execution_time_seconds: float
    failure_type: str | None = None


class SQLExecutor:
    """Evaluate generated SQL queries using SQLite."""

    def evaluate(
        self,
        rule: EvaluationRule,
        dataset_dir: str | Path,
        workspace_dir: str | Path,
        query: str,
    ) -> SQLExecutionResult:
        """Execute a query and compare its result with expected output."""

        if rule.method != "sql_execution":
            raise ValueError("Evaluation rule must use sql_execution.")

        if rule.engine != "sqlite":
            raise NotImplementedError(
                f"Unsupported SQL engine: {rule.engine}"
            )

        if not query.strip():
            raise ValueError("SQL query cannot be empty.")

        dataset_dir = Path(dataset_dir).resolve()
        workspace_dir = Path(workspace_dir).resolve()

        schema_path = self._resolve_input(
            dataset_dir, rule.schema_file
        )
        data_path = self._resolve_input(
            dataset_dir, rule.data_file
        )
        expected_path = self._resolve_input(
            dataset_dir, rule.expected_file
        )
        query_path = self._resolve_output(
            workspace_dir, rule.query_file
        )

        query_path.parent.mkdir(parents=True, exist_ok=True)
        query_path.write_text(query, encoding="utf-8")

        expected = json.loads(expected_path.read_text(encoding="utf-8"))

        if not isinstance(expected, list):
            raise ValueError("Expected SQL result must be a JSON array.")

        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row

        start = time.perf_counter()

        try:
            # Load trusted fixture files before restricting SQL access.
            connection.executescript(
                schema_path.read_text(encoding="utf-8")
            )
            connection.executescript(
                data_path.read_text(encoding="utf-8")
            )

            # Restrict generated queries to read-only operations.
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(self._authorize_read_only)

            deadline = start + rule.timeout_seconds

            connection.set_progress_handler(
                lambda: int(time.perf_counter() > deadline),
                1000,
            )

            cursor = connection.execute(query)

            if cursor.description is None:
                raise ValueError("Query must return a result set.")

            actual = [
                dict(row)
                for row in cursor.fetchall()
            ]

            actual_columns = [column[0] for column in cursor.description]
            expected_columns = list(expected[0].keys()) if expected else []

            if actual_columns != expected_columns:
                return SQLExecutionResult(
                    passed=False,
                    actual=actual,
                    expected=expected,
                    error=(
                        f"Column mismatch: expected {expected_columns}, "
                        f"got {actual_columns}"
                    ),
                    execution_time_seconds=time.perf_counter() - start,
                    failure_type="schema_mismatch",
                )

            passed = self._compare(
                actual,
                expected,
                rule.order_matters,
            )

            return SQLExecutionResult(
                passed=passed,
                actual=actual,
                expected=expected,
                error=None if passed else "Result values do not match.",
                execution_time_seconds=time.perf_counter() - start,
                failure_type=None if passed else "result_mismatch",
            )

        except (sqlite3.Error, ValueError) as error:
            return SQLExecutionResult(
                passed=False,
                actual=[],
                expected=expected,
                error=str(error),
                execution_time_seconds=time.perf_counter() - start,
                failure_type="execution_error",
            )

        finally:
            connection.close()

    @staticmethod
    def _authorize_read_only(action, arg1, arg2, database, trigger):
        """Allow only read-only SQL operations."""

        allowed = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE,
        }

        if action in allowed:
            return sqlite3.SQLITE_OK

        return sqlite3.SQLITE_DENY

    @staticmethod
    def _compare(
        actual: list[dict],
        expected: list[dict],
        order_matters: bool,
    ) -> bool:
        """Compare SQL results, optionally ignoring row order."""

        if order_matters:
            return actual == expected

        normalize = lambda rows: sorted(
            json.dumps(row, sort_keys=True, ensure_ascii=False)
            for row in rows
        )

        return normalize(actual) == normalize(expected)

    @staticmethod
    def _resolve_input(base_dir: Path, relative_path: str) -> Path:
        """Resolve an existing input file inside its base directory."""

        path = Path(relative_path)

        if path.is_absolute():
            raise ValueError(f"Absolute path not allowed: {relative_path}")

        resolved = (base_dir / path).resolve()

        if not resolved.is_relative_to(base_dir):
            raise ValueError(f"Path escapes dataset directory: {relative_path}")

        if not resolved.is_file():
            raise FileNotFoundError(f"File not found: {resolved}")

        return resolved

    @staticmethod
    def _resolve_output(base_dir: Path, relative_path: str) -> Path:
        """Resolve an output path inside the workspace."""

        path = Path(relative_path)

        if path.is_absolute():
            raise ValueError(f"Absolute path not allowed: {relative_path}")

        resolved = (base_dir / path).resolve()

        if not resolved.is_relative_to(base_dir):
            raise ValueError(f"Path escapes workspace: {relative_path}")

        return resolved