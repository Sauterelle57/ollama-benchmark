"""Run a targeted end-to-end benchmark."""

from ollama_benchmark.benchmark_runner import BenchmarkRunner


MODEL = "gemma4:latest"
DATASET_ID = "typescript"
TEST_ID = "ts_001"


def main():
    runner = BenchmarkRunner(
        dataset_path="datasets/benchmark.yaml",
        output_dir="results/raw",
    )

    try:
        runner.load()

        # Keep only the requested dataset and test.
        runner.benchmark.datasets = [
            dataset
            for dataset in runner.benchmark.datasets
            if dataset.id == DATASET_ID
        ]

        if not runner.benchmark.datasets:
            raise ValueError(f"Dataset '{DATASET_ID}' not found.")

        dataset = runner.benchmark.datasets[0]
        dataset.tests = [
            test for test in dataset.tests if test.id == TEST_ID
        ]

        if not dataset.tests:
            raise ValueError(f"Test '{TEST_ID}' not found.")

        experiment_id = runner.run([MODEL])

        print(f"\nExperiment completed: {experiment_id}")

    finally:
        runner.ollama_client.close()


if __name__ == "__main__":
    main()