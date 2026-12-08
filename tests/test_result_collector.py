import json
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from ollama_benchmark.result_collector import ResultCollector
from ollama_benchmark.result_schemas import BenchmarkRunResult


@pytest.fixture
def benchmark_result():
    return BenchmarkRunResult(
        run_id=uuid4(),
        experiment_id=uuid4(),
        timestamp=datetime(2026, 12, 8, 19, 45, tzinfo=timezone.utc),
        benchmark={
            "id": "ollama-model-benchmark",
            "name": "ollama-benchmark",
            "version": "1.0",
            "dataset_id": "sql",
            "test_id": "sql_001",
            "test_name": "Find customers with multiple orders",
            "language": "en",
            "difficulty": "easy",
        },
        model={"name": "gemma4:latest"},
        generation={
            "temperature": 0,
            "seed": 42,
            "num_predict": 1024,
            "think": False,
        },
        response={
            "raw": "SELECT * FROM customers;",
            "parsed": "SELECT * FROM customers;",
        },
        evaluation={
            "method": "sql_execution",
            "passed": True,
        },
        performance={
            "eval_count": 90,
            "generation_tokens_per_second": 149.37,
        },
    )


def test_save_result(benchmark_result, tmp_path):
    collector = ResultCollector(tmp_path)

    file_path = collector.save(benchmark_result)

    assert file_path.exists()
    assert file_path.name == f"{benchmark_result.run_id}.json"


def test_saved_result_is_valid_json(benchmark_result, tmp_path):
    collector = ResultCollector(tmp_path)

    file_path = collector.save(benchmark_result)

    data = json.loads(file_path.read_text(encoding="utf-8"))

    assert data["model"]["name"] == "gemma4:latest"
    assert data["evaluation"]["passed"] is True


def test_result_is_saved_in_date_directory(benchmark_result, tmp_path):
    collector = ResultCollector(tmp_path)

    file_path = collector.save(benchmark_result)

    assert file_path.parent.name == "2026-12-08"


def test_existing_result_is_not_overwritten(benchmark_result, tmp_path):
    collector = ResultCollector(tmp_path)

    collector.save(benchmark_result)

    with pytest.raises(FileExistsError):
        collector.save(benchmark_result)