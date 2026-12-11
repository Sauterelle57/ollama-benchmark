"""Dispatch evaluation rules to specialized evaluators."""

from pathlib import Path

from ollama_benchmark.basic_evaluators import BasicEvaluator
from ollama_benchmark.javascript_executor import JavaScriptExecutor
from ollama_benchmark.node_project_executor import NodeProjectExecutor
from ollama_benchmark.python_executor import PythonExecutor
from ollama_benchmark.response_parser import ResponseParser
from ollama_benchmark.schemas import EvaluationRule
from ollama_benchmark.sql_executor import SQLExecutor


class EvaluationDispatcher:
    """Select and execute the appropriate evaluation method."""

    def __init__(self):
        self.sql_executor = SQLExecutor()
        self.basic_evaluator = BasicEvaluator()
        self.python_executor = PythonExecutor()
        self.response_parser = ResponseParser()
        self.javascript_executor = JavaScriptExecutor()
        self.node_project_executor = NodeProjectExecutor()

    def evaluate(
        self,
        rule: EvaluationRule,
        dataset_dir: str | Path,
        workspace_dir: str | Path,
        response: str,
    ):
        """Evaluate a generated response using the configured method."""

        if rule.method == "code_execution" and rule.language == "python":
            parsed_response = self.response_parser.parse_code(response)

            return self.python_executor.evaluate(
                rule=rule,
                dataset_dir=dataset_dir,
                workspace_dir=workspace_dir,
                response=parsed_response,
            )

        if rule.method == "code_execution" and rule.language == "javascript":
            parsed_response = self.response_parser.parse_code(response)

            return self.javascript_executor.evaluate(
                rule=rule,
                dataset_dir=dataset_dir,
                workspace_dir=workspace_dir,
                response=parsed_response,
            )

        if rule.method == "unit_tests" and rule.runtime == "node":
            return self.node_project_executor.evaluate(
                rule=rule,
                dataset_dir=dataset_dir,
                workspace_dir=workspace_dir,
                response=response,
            )

        if rule.method == "sql_execution":
            parsed_response = self.response_parser.parse_sql(response)

            return self.sql_executor.evaluate(
                rule=rule,
                dataset_dir=dataset_dir,
                workspace_dir=workspace_dir,
                query=parsed_response,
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