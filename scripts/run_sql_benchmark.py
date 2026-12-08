"""Run and save a single SQL benchmark test."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from ollama_benchmark.system_monitor import (
    SystemMonitor,
    summarize_samples,
)
from ollama_benchmark.dataset_loader import DatasetLoader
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
)
from ollama_benchmark.sql_executor import SQLExecutor


# Configuration
DATASET_PATH = Path("datasets/benchmark.yaml")
MODEL = "gemma4:latest"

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
        if dataset.id == "sql"
    )

    test = next(
        test for test in dataset.tests
        if test.id == "sql_001"
    )

    rule = test.evaluation[0]

    # 2. Prepare prompt with database schema
    schema_path = DATASET_PATH.parent / rule.schema_file
    schema = schema_path.read_text(encoding="utf-8")

    prompt = f"""{test.prompt}

Database schema:
{schema}
"""

    # 3. Generate response and monitor system resources
    with SystemMonitor(interval=0.2) as monitor:
        with OllamaClient() as client:
            print(f"Model: {MODEL}")
            print(f"Test: {test.name}")
            print("Generating...")

            generation = client.generate(
                model=MODEL,
                prompt=prompt,
                options=GENERATION_OPTIONS,
                think=THINK,
                keep_alive="5m",
            )

            models = client.list_models()

        raw_response = generation["response"]

        # 4. Parse response
        query = ResponseParser.parse_sql(raw_response)

        # 5. Evaluate SQL
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:
            evaluation = SQLExecutor().evaluate(
                rule=rule,
                dataset_dir=DATASET_PATH.parent,
                workspace_dir=temp_dir,
                query=query,
            )

    # 6. Summarize system metrics
    system_summary = summarize_samples(monitor.samples)

    # 7. Retrieve model digest
    model_info = next(
        (item for item in models if item["name"] == MODEL),
        {},
    )

    # 8. Calculate generation speed
    eval_duration = generation.get("eval_duration", 0)
    eval_count = generation.get("eval_count", 0)

    tokens_per_second = (
        eval_count / (eval_duration / 1e9)
        if eval_duration > 0
        else None
    )

    # 9. Build structured result
    result = BenchmarkRunResult(
        run_id=uuid4(),
        experiment_id=uuid4(),
        timestamp=datetime.now(timezone.utc),
        system=system_summary,

        benchmark=BenchmarkInfo(
            name="ollama-benchmark",
            version="1.0",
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
            parsed=query,
        ),

        evaluation=EvaluationData(
            method=rule.method,
            passed=evaluation.passed,
            failure_type=evaluation.failure_type,
            error=evaluation.error,
            actual=evaluation.actual,
            expected=evaluation.expected,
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
            execution_time_seconds=evaluation.execution_time_seconds,
        ),
    )

    # 10. Save result
    collector = ResultCollector()

    file_path = collector.save(result)

    # 11. Display summary
    print("\n=== Benchmark result ===")
    print("Passed:", result.evaluation.passed)
    print("Failure:", result.evaluation.failure_type)
    print("Tokens/s:", result.performance.generation_tokens_per_second)
    print("Run ID:", result.run_id)
    print("Saved to:", file_path)


if __name__ == "__main__":
    main()