"""Dispatch evaluation rules to specialized evaluators."""

from pathlib import Path

from ollama_benchmark.basic_evaluators import BasicEvaluator
from ollama_benchmark.python_executor import PythonExecutor
from ollama_benchmark.schemas import EvaluationRule
from ollama_benchmark.sql_executor import SQLExecutor


class EvaluationDispatcher:
    """Select and execute the appropriate evaluation method."""

    def __init__(self):
        self.sql_executor = SQLExecutor()
        self.basic_evaluator = BasicEvaluator()
        self.python_executor = PythonExecutor()

    def evaluate(
        self,
        rule: EvaluationRule,
        dataset_dir: str | Path,
        workspace_dir: str | Path,
        response: str,
    ):
        """Evaluate a generated response using the configured method."""

        if rule.method == "code_execution" and rule.language == "python":
            return self.python_executor.evaluate(
                rule=rule,
                dataset_dir=dataset_dir,
                workspace_dir=workspace_dir,
                response=response,
            )

        if rule.method == "sql_execution":
            return self.sql_executor.evaluate(
                rule=rule,
                dataset_dir=dataset_dir,
                workspace_dir=workspace_dir,
                query=response,
            )

        if rule.method == "exact_match":
            return self.basic_evaluator.exact_match(
                response=response,
                expected=rule.expected,
            )

        if rule.method == "contains":
            return self.basic_evaluator.contains(
                response=response,
                expected=rule.expected,
            )

        raise NotImplementedError(
            f"Evaluation method not implemented: {rule.method}"
        )