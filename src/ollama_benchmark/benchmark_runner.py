"""Orchestrate benchmark experiments."""

from pathlib import Path
from uuid import UUID, uuid4

from ollama_benchmark.dataset_loader import DatasetLoader
from ollama_benchmark.result_collector import ResultCollector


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

        for dataset in self.benchmark.datasets:
            print(f"\nDataset: {dataset.name}")

            for test in dataset.tests:
                print(f"  - {test.id}: {test.name}")