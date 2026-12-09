"""Run and save a single JavaScript benchmark test."""

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ollama_benchmark.dataset_loader import DatasetLoader
from ollama_benchmark.evaluation_dispatcher import EvaluationDispatcher
from ollama_benchmark.ollama_client import OllamaClient
from ollama_benchmark.result_collector import ResultCollector
from ollama_benchmark.result_schemas import (
    BenchmarkInfo,
    BenchmarkRunResult,
    EvaluationData,
    GenerationParameters,
    ModelInfo,
    PerformanceData,
    ResponseData,
)
from ollama_benchmark.system_monitor import (
    SystemMonitor,
    summarize_samples,
)


# Configuration
DATASET_PATH = Path("datasets/benchmark.yaml")
MODEL = "gemma4:latest"
TEST_ID = "js_002"

GENERATION_OPTIONS = {
    "temperature": 0,
    "seed": 42,
    "num_predict": 1024,
}

THINK = False


def main():
    # 1. Load benchmark
    benchmark = DatasetLoader().load(DATASET_PATH)

    dataset = next(
        dataset for dataset in benchmark.datasets
        if dataset.id == "javascript"
    )

    test = next(
        test for test in dataset.tests
        if test.id == TEST_ID
    )

    rule = test.evaluation[0]

    # 2. Generate response and monitor system resources
    with SystemMonitor(interval=0.2) as monitor:
        with OllamaClient() as client:
            print(f"Model: {MODEL}")
            print(f"Test: {test.name}")
            print("Generating...")

            generation = client.generate(
                model=MODEL,
                prompt=test.prompt,
                options=GENERATION_OPTIONS,
                think=THINK,
                keep_alive="5m",
            )

            models = client.list_models()

        raw_response = generation["response"]

        # 3. Evaluate generated JavaScript
        with tempfile.TemporaryDirectory() as temp_dir:
            evaluation = EvaluationDispatcher().evaluate(
                rule=rule,
                dataset_dir=DATASET_PATH.parent,
                workspace_dir=temp_dir,
                response=raw_response,
            )

    # 4. Summarize system metrics
    system_summary = summarize_samples(monitor.samples)

    # 5. Retrieve model digest
    model_info = next(
        (item for item in models if item["name"] == MODEL),
        {},
    )

    # 6. Calculate generation speed
    eval_duration = generation.get("eval_duration", 0)
    eval_count = generation.get("eval_count", 0)

    tokens_per_second = (
        eval_count / (eval_duration / 1e9)
        if eval_duration > 0
        else None
    )

    # 7. Build structured result
    result = BenchmarkRunResult(
        run_id=uuid4(),
        experiment_id=uuid4(),
        timestamp=datetime.now(timezone.utc),
        system=system_summary,

        benchmark=BenchmarkInfo(
            id=benchmark.benchmark.id,
            name="ollama-benchmark",
            version=benchmark.benchmark.version,
            dataset_id=dataset.id,
            test_id=test.id,
            test_name=test.name,
            language=test.language,
            difficulty=test.difficulty,
        ),

        model=ModelInfo(
            name=MODEL,
            digest=model_info.get("digest"),
        ),

        generation=GenerationParameters(
            temperature=GENERATION_OPTIONS["temperature"],
            seed=GENERATION_OPTIONS["seed"],
            num_predict=GENERATION_OPTIONS["num_predict"],
            think=THINK,
        ),

        response=ResponseData(
            raw=raw_response,
            parsed=raw_response.strip(),
        ),

        evaluation=EvaluationData(
            method=rule.method,
            passed=evaluation.passed,
            failure_type=evaluation.failure_type,
            error=evaluation.error,
            actual=evaluation.actual,
            expected=evaluation.expected,
            execution_time_seconds=evaluation.execution_time_seconds,
        ),

        performance=PerformanceData(
            load_duration_ns=generation.get("load_duration"),
            prompt_eval_duration_ns=generation.get(
                "prompt_eval_duration"
            ),
            eval_duration_ns=eval_duration,
            prompt_eval_count=generation.get("prompt_eval_count"),
            eval_count=eval_count,
            generation_tokens_per_second=tokens_per_second,
        ),
    )

    # 8. Save result
    file_path = ResultCollector().save(result)

    # 9. Display summary
    print("\n=== Benchmark result ===")
    print("Passed:", result.evaluation.passed)
    print("Failure:", result.evaluation.failure_type)
    print("Error:", result.evaluation.error)
    print("Tokens/s:", result.performance.generation_tokens_per_second)
    print("Execution time:", result.evaluation.execution_time_seconds)
    print("Run ID:", result.run_id)
    print("Saved to:", file_path)


if __name__ == "__main__":
    main()