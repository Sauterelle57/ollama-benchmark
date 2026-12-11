"""Run the complete benchmark against selected models."""

from ollama_benchmark.benchmark_runner import BenchmarkRunner

MODELS = [
    "gemma4:latest",
    "qwen3.5:9b",
    "gpt-oss:20b",
    "qwen3-coder:30b",
    "gemma4:26b",
    "qwen4:latest",
]


def main():
    runner = BenchmarkRunner(
        dataset_path="datasets/benchmark.yaml",
        output_dir="results/raw",
    )

    try:
        runner.load()

        print(f"Models: {', '.join(MODELS)}")
        print(f"Datasets: {len(runner.benchmark.datasets)}")
        print(
            "Tests:",
            sum(len(dataset.tests) for dataset in runner.benchmark.datasets),
        )

        experiment_id = runner.run(MODELS)

        print(f"\nExperiment completed: {experiment_id}")

    finally:
        runner.ollama_client.close()


if __name__ == "__main__":
    main()
