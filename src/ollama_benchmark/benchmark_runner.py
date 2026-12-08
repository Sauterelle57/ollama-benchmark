"""Orchestrate benchmark experiments."""

from pathlib import Path
from uuid import UUID, uuid4
from tempfile import TemporaryDirectory
from statistics import mean
from datetime import datetime, timezone

from ollama_benchmark.dataset_loader import DatasetLoader
from ollama_benchmark.result_collector import ResultCollector
from ollama_benchmark.evaluation_dispatcher import EvaluationDispatcher
from ollama_benchmark.model_manager import ModelManager
from ollama_benchmark.ollama_client import OllamaClient
from ollama_benchmark.response_parser import ResponseParser
from ollama_benchmark.system_monitor import (
    SystemMonitor,
    summarize_samples,
)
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
            self.run_model(model, experiment_id)

        return experiment_id


    def run_model(
        self,
        model: str,
        experiment_id: UUID,
    ) -> None:
        """Run all benchmark datasets for a specific model."""

        print(f"\n=== Model: {model} ===")

        already_loaded = self.model_manager.is_loaded(model)

        if not already_loaded:
            print("Loading model...")
            self.model_manager.load_model(model)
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
                    tokens_per_second = [
                        result["eval_count"] / result["eval_duration"] * 1_000_000_000
                        for result in performance_results
                        if result.get("eval_duration", 0) > 0
                    ]

                    load_durations = [
                        result["load_duration"] / 1_000_000_000
                        for result in performance_results
                    ]

                    prompt_durations = [
                        result["prompt_eval_duration"] / 1_000_000_000
                        for result in performance_results
                    ]

                    generation_durations = [
                        result["eval_duration"] / 1_000_000_000
                        for result in performance_results
                    ]

                    print("\nAverage performance:")
                    print(f"Load: {mean(load_durations):.3f}s")
                    print(f"Prompt processing: {mean(prompt_durations):.3f}s")
                    print(f"Generation: {mean(generation_durations):.3f}s")

                    if tokens_per_second:
                        print(f"Generation speed: {mean(tokens_per_second):.2f} tokens/s")

                    print("\nSystem resource usage:")

                    if system_summary["cpu"]:
                        print(
                            f"CPU average: "
                            f"{system_summary['cpu']['avg_percent']:.1f}%"
                        )

                    if system_summary["ram"]:
                        print(
                            f"RAM average: "
                            f"{system_summary['ram']['avg_used_gb']:.2f} GB"
                        )

                    for gpu in system_summary["gpu"]["devices"]:
                        print(f"GPU {gpu['index']}:")
                        print(f"  Average utilization: {gpu['avg_utilization_percent']:.1f}%")
                        print(f"  Maximum VRAM: {gpu['max_vram_used_gb']:.2f} GB")
                        print(f"  Maximum temperature: {gpu['max_temperature_c']} °C")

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

                            with TemporaryDirectory() as workspace:
                                result = self.evaluation_dispatcher.evaluate(
                                    rule=rule,
                                    dataset_dir=dataset_dir,
                                    workspace_dir=Path(workspace),
                                    response=quality_response["response"],
                                )

                            print("Passed:", result.passed)
                            print("Failure:", result.failure_type)
                            print("Error:", result.error)

        finally:
            if not already_loaded:
                print(f"\nUnloading model: {model}")
                self.model_manager.unload_model(model)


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