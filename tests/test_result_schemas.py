from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from ollama_benchmark.result_schemas import (
    BenchmarkRunResult,
)


@pytest.fixture
def valid_result():
    return {
        "run_id": uuid4(),
        "experiment_id": uuid4(),
        "timestamp": datetime.now(timezone.utc),
        "benchmark": {
            "id": "ollama-model-benchmark",
            "name": "ollama-benchmark",
            "version": "1.0",
            "dataset_id": "sql",
            "test_id": "sql_001",
            "test_name": "Find customers with multiple orders",
            "language": "en",
            "difficulty": "easy",
        },
        "model": {
            "name": "gemma4:latest",
            "digest": "model-digest",
        },
        "generation": {
            "temperature": 0,
            "seed": 42,
            "num_predict": 1024,
            "think": False,
        },
        "response": {
            "raw": "SELECT * FROM customers;",
            "parsed": "SELECT * FROM customers;",
        },
        "evaluation": {
            "method": "sql_execution",
            "passed": True,
            "failure_type": None,
            "error": None,
            "actual": [{"id": 1}],
            "expected": [{"id": 1}],
            "execution_time_seconds": 0.002,
        },
        "performance": {
            "load_duration_ns": 4458000000,
            "prompt_eval_duration_ns": 395000000,
            "eval_duration_ns": 603000000,
            "prompt_eval_count": 144,
            "eval_count": 90,
            "generation_tokens_per_second": 149.37,
        },
    }


def test_valid_result(valid_result):
    result = BenchmarkRunResult.model_validate(valid_result)

    assert result.model.name == "gemma4:latest"
    assert result.evaluation.passed is True


def test_result_serialization(valid_result):
    result = BenchmarkRunResult.model_validate(valid_result)

    serialized = result.model_dump(mode="json")

    assert serialized["model"]["name"] == "gemma4:latest"
    assert isinstance(serialized["run_id"], str)


def test_system_snapshot_is_optional(valid_result):
    result = BenchmarkRunResult.model_validate(valid_result)

    assert result.system.cpu is None
    assert result.system.ram is None
    assert result.system.gpu is None


def test_unknown_fields_are_rejected(valid_result):
    valid_result["unknown_field"] = "unexpected"

    with pytest.raises(ValidationError):
        BenchmarkRunResult.model_validate(valid_result)


def test_missing_required_field_is_rejected(valid_result):
    del valid_result["model"]

    with pytest.raises(ValidationError):
        BenchmarkRunResult.model_validate(valid_result)