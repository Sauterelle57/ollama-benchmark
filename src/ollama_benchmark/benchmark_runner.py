"""Orchestrate benchmark experiments."""

import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import UUID, uuid4

from ollama_benchmark.dataset_loader import DatasetLoader
from ollama_benchmark.evaluation_dispatcher import EvaluationDispatcher
from ollama_benchmark.model_manager import ModelManager
from ollama_benchmark.ollama_client import OllamaClient
from ollama_benchmark.response_parser import ResponseParser
from ollama_benchmark.result_collector import ResultCollector
from ollama_benchmark.result_schemas import (
    BenchmarkInfo,
    BenchmarkRunResult,
    EvaluationData,
    GenerationParameters,
    ModelInfo,
    PerformanceData,
    ResponseData,
    SystemSnapshot,
)
from ollama_benchmark.system_monitor import (
    SystemMonitor,
    summarize_samples,
)


class BenchmarkRunner:
    """Orchestrate benchmark experiments across models and datasets."""

    def __init__(
        self,
        dataset_path: str | Path,
        output_dir: str | Path = "results/raw",
    ):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)

        self.dataset_loader = DatasetLoader()
        self.result_collector = ResultCollector(self.output_dir)

        self.benchmark = None
        self.experiment_id: UUID | None = None

        self.ollama_client = OllamaClient()
        self.model_manager = ModelManager(self.ollama_client)
        self.evaluation_dispatcher = EvaluationDispatcher()
        self.system_monitor = SystemMonitor(interval=0.2)
        self.response_parser = ResponseParser()

    def load(self):
        """Load and validate the benchmark dataset."""
        self.benchmark = self.dataset_loader.load(
            self.dataset_path
        )

        return self.benchmark

    def create_experiment(self) -> UUID:
        """Create a unique identifier for a benchmark experiment."""
        self.experiment_id = uuid4()
        return self.experiment_id

    def get_repetitions(self) -> dict[str, int]:
        """Return configured benchmark repetitions."""
        if self.benchmark is None:
            self.load()

        return self.benchmark.defaults.repetitions.model_dump()

    def run(
        self,
        models: list[str],
    ) -> UUID:
        """Initialize and orchestrate a benchmark experiment."""

        if self.benchmark is None:
            self.load()

        experiment_id = self.create_experiment()

        print(f"Experiment ID: {experiment_id}")
        print(f"Repetitions: {self.get_repetitions()}")

        for model in models:
            try:
                self.run_model(model, experiment_id)

            except (RuntimeError, ValueError, OSError) as error:
                print(f"\nBenchmark failed for model '{model}': {error}")
                continue

        return experiment_id

    def run_model(
        self,
        model: str,
        experiment_id: UUID,
    ) -> None:
        """Run all benchmark datasets for a specific model."""

        print(f"\n=== Model: {model} ===")

        model_info = next(
            (
                item
                for item in self.ollama_client.list_models()
                if item["name"] == model
            ),
            None,
        )

        if model_info is None:
            raise ValueError(f"Model '{model}' not found in Ollama.")

        model_digest = model_info["digest"]

        already_loaded = self.model_manager.is_loaded(model)
        cold_load_duration_ns = None

        if not already_loaded:
            print("Loading model...")
            load_result = self.model_manager.load_model(model)
            cold_load_duration_ns = load_result.get("load_duration")
        else:
            print("Model already loaded.")

        try:
            dataset_dir = self.dataset_path.resolve().parent

            for dataset in self.benchmark.datasets:
                print(f"\nDataset: {dataset.name}")

                for test in dataset.tests:
                    print(f"\n--- {test.id}: {test.name} ---")

                    prompt = test.prompt

                    # Add the database schema to SQL prompts.
                    for rule in test.evaluation:
                        if rule.method == "sql_execution":
                            schema_path = dataset_dir / rule.schema_file
                            schema = schema_path.read_text(encoding="utf-8")

                            prompt += f"\n\nDatabase schema:\n```sql\n{schema}\n```"

                    repetitions = self.get_repetitions()

                    # 1. Performance benchmark
                    print(f"\n=== Performance ({repetitions['performance']} runs) ===")

                    performance_results = []

                    self.system_monitor.start()

                    try:
                        for run in range(repetitions["performance"]):
                            print(f"Performance run {run + 1}...")

                            response = self.generate_response(
                                model=model,
                                prompt=prompt,
                            )

                            performance_results.append(response)

                    finally:
                        samples = self.system_monitor.stop()

                    system_summary = summarize_samples(samples)

                    # Calculate average performance metrics.
                    performance_summary = self.summarize_performance(performance_results)
                    performance_summary.cold_load_duration_ns = cold_load_duration_ns

                    print("\nAverage performance:")

                    if performance_summary.cold_load_duration_ns is not None:
                        print(
                            f"Cold load: "
                            f"{performance_summary.cold_load_duration_ns / 1e9:.3f}s"
                        )

                    if performance_summary.prompt_eval_duration_ns is not None:
                        print(
                            f"Prompt processing: "
                            f"{performance_summary.prompt_eval_duration_ns / 1e9:.3f}s"
                        )

                    if performance_summary.eval_duration_ns is not None:
                        print(
                            f"Generation: "
                            f"{performance_summary.eval_duration_ns / 1e9:.3f}s"
                        )

                    if performance_summary.generation_tokens_per_second is not None:
                        print(
                            f"Generation speed: "
                            f"{performance_summary.generation_tokens_per_second:.2f} tokens/s"
                        )
                    # 2. Quality benchmark
                    print(f"\n=== Quality ({repetitions['quality']} run(s)) ===")

                    for run in range(repetitions["quality"]):
                        print(f"\nQuality run {run + 1}...")

                        quality_response = self.generate_response(
                            model=model,
                            prompt=prompt,
                        )

                        print("\nResponse:")
                        print(quality_response["response"])

                        if quality_response.get("done_reason") == "length":
                            print("Warning: response truncated, skipping evaluation.")
                            continue

                        for index, rule in enumerate(test.evaluation, start=1):
                            print(f"\nEvaluation {index}: {rule.method}")

                            result = self._evaluate_rule(
                                rule=rule,
                                dataset_dir=dataset_dir,
                                response=quality_response["response"],
                            )

                            run_result = self.build_run_result(
                                model=model,
                                model_digest=model_digest,
                                experiment_id=experiment_id,
                                dataset=dataset,
                                test=test,
                                rule=rule,
                                raw_response=quality_response["response"],
                                evaluation_result=result,
                                performance=performance_summary,
                                system_summary=system_summary,
                            )

                            saved_path = self.result_collector.save(run_result)

                            print(f"Saved result: {saved_path}")

                            print("Passed:", result.passed)
                            print("Failure:", result.failure_type)
                            print("Error:", result.error)

        finally:
            if not already_loaded:
                print(f"\nUnloading model: {model}")
                self.model_manager.unload_model(model)

    def get_model_digest(self, model: str) -> str | None:
        """Return the digest of a locally available Ollama model."""
        models = self.ollama_client.list_models()

        for item in models:
            if item.get("name") == model:
                return item.get("digest")

        return None

    def build_run_result(
        self,
        model: str,
        model_digest: str | None,
        experiment_id: UUID,
        dataset,
        test,
        rule,
        raw_response: str,
        evaluation_result,
        performance: PerformanceData,
        system_summary: dict,
    ) -> BenchmarkRunResult:
        """Build a structured result for one evaluation."""

        parsed_response = None
        parse_error = None

        if rule.method == "sql_execution":
            parsed_response = self.response_parser.parse_sql(raw_response)

        elif rule.method == "code_execution" and rule.language in (
            "python",
            "javascript",
        ):
            parsed_response = self.response_parser.parse_code(raw_response)

        elif rule.method == "unit_tests" and rule.runtime == "node":
            try:
                parsed_files = self.response_parser.parse_files(
                    raw_response,
                    rule.generated_files,
                )
                parsed_response = json.dumps(
                    parsed_files,
                    ensure_ascii=False,
                )
            except ValueError as error:
                parse_error = str(error)
                print("PARSE ERROR:", repr(parse_error))

        if parse_error:
            if parse_error.startswith(
                (
                    "Unexpected generated files:",
                    "Missing generated files:",
                )
            ):
                evaluation_result.failure_type = "contract_violation"
            else:
                evaluation_result.failure_type = "parse_error"

            evaluation_result.passed = False
            evaluation_result.error = parse_error

        print("FAILURE TYPE:", evaluation_result.failure_type)

        # Benchmark information.
        benchmark_info = BenchmarkInfo(
            id=self.benchmark.benchmark.id,
            name=self.benchmark.benchmark.description,
            version=self.benchmark.benchmark.version,
            dataset_id=dataset.id,
            test_id=test.id,
            test_name=test.name,
            language=test.language,
            difficulty=test.difficulty,
        )

        # Generation configuration.
        config = self.benchmark.defaults.generation

        return BenchmarkRunResult(
            run_id=uuid4(),
            experiment_id=experiment_id,
            timestamp=datetime.now(UTC),
            benchmark=benchmark_info,
            model=ModelInfo(
                name=model,
                digest=model_digest,
            ),
            generation=GenerationParameters(
                temperature=config.temperature,
                seed=config.seed,
                num_predict=config.num_predict,
                think=False,
            ),
            response=ResponseData(
                raw=raw_response,
                parsed=parsed_response,
                parse_error=parse_error,
            ),
            evaluation=EvaluationData(
                method=rule.method,
                passed=evaluation_result.passed,
                failure_type=evaluation_result.failure_type,
                error=evaluation_result.error,
                actual=evaluation_result.actual,
                expected=evaluation_result.expected,
                execution_time_seconds=getattr(
                    evaluation_result,
                    "execution_time_seconds",
                    None,
                ),
            ),
            performance=performance,
            system=SystemSnapshot(
                cpu=system_summary.get("cpu"),
                ram=system_summary.get("ram"),
                gpu=system_summary.get("gpu"),
            ),
        )

    def summarize_performance(self, results: list[dict]) -> PerformanceData:
        """Calculate average performance metrics across repetitions."""

        def average(key: str) -> int | None:
            values = [result[key] for result in results if result.get(key) is not None]
            return round(mean(values)) if values else None

        total_eval_count = sum(
            result.get("eval_count", 0) for result in results
        )
        total_eval_duration = sum(
            result.get("eval_duration", 0) for result in results
        )

        total_prompt_count = sum(
            result.get("prompt_eval_count", 0)
            for result in results
        )

        total_prompt_duration = sum(
            result.get("prompt_eval_duration", 0)
            for result in results
        )

        total_eval_count = sum(
            result.get("eval_count", 0)
            for result in results
        )

        total_eval_duration = sum(
            result.get("eval_duration", 0)
            for result in results
        )

        total_duration = sum(
            result.get("total_duration", 0)
            for result in results
        )

        prompt_tokens_per_second = (
            total_prompt_count / total_prompt_duration * 1_000_000_000
            if total_prompt_duration > 0
            else None
        )

        generation_tokens_per_second = (
            total_eval_count / total_eval_duration * 1_000_000_000
            if total_eval_duration > 0
            else None
        )

        total_tokens_per_second = (
            (total_prompt_count + total_eval_count)
            / total_duration * 1_000_000_000
            if total_duration > 0
            else None
        )

        return PerformanceData(
            total_duration_ns=average("total_duration"),
            load_duration_ns=average("load_duration"),
            prompt_eval_duration_ns=average("prompt_eval_duration"),
            eval_duration_ns=average("eval_duration"),
            prompt_eval_count=average("prompt_eval_count"),
            eval_count=average("eval_count"),
            prompt_tokens_per_second=prompt_tokens_per_second,
            generation_tokens_per_second=generation_tokens_per_second,
            total_tokens_per_second=total_tokens_per_second,
        )

    def generate_response(
        self,
        model: str,
        prompt: str,
    ) -> dict:
        """Generate a response using the benchmark configuration."""

        config = self.benchmark.defaults.generation

        return self.ollama_client.generate(
            model=model,
            prompt=prompt,
            options={
                "temperature": config.temperature,
                "seed": config.seed,
                "num_predict": config.num_predict,
            },
            keep_alive="10m",
            think=False,
        )

    def _evaluate_rule(
        self,
        rule,
        dataset_dir: Path,
        response: str,
    ):
        """Evaluate one rule without interrupting the benchmark."""

        try:
            with TemporaryDirectory() as workspace:
                return self.evaluation_dispatcher.evaluate(
                    rule=rule,
                    dataset_dir=dataset_dir,
                    workspace_dir=Path(workspace),
                    response=response,
                )

        except (RuntimeError, ValueError, TypeError, OSError) as error:
            print(f"Evaluation failed: {error}")

            return SimpleNamespace(
                passed=False,
                failure_type="evaluation_error",
                error=str(error),
                actual=None,
                expected=None,
                execution_time_seconds=None,
            )
