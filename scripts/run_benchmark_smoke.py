"""Run a targeted end-to-end benchmark."""

from ollama_benchmark.benchmark_runner import BenchmarkRunner


MODEL = "gemma4:latest"
DATASET_ID = "python"
TEST_ID = "py_003"

def main():
    runner = BenchmarkRunner(
        dataset_path="datasets/benchmark.yaml",
        output_dir="results/raw",
    )

    try:
        runner.load()

        experiment_id = runner.run([MODEL])

        print(f"\nExperiment completed: {experiment_id}")

    finally:
        runner.ollama_client.close()


if __name__ == "__main__":
    main()