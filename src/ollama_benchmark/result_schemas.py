"""Schemas for benchmark execution results."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Base model rejecting unknown fields."""

    model_config = ConfigDict(extra="forbid")


class BenchmarkInfo(StrictModel):
    id: str
    name: str
    version: str
    dataset_id: str
    test_id: str
    test_name: str
    language: str
    difficulty: str


class ModelInfo(StrictModel):
    name: str
    digest: str | None = None


class GenerationParameters(StrictModel):
    temperature: float
    seed: int | None = None
    num_predict: int
    think: bool | str | None = None


class ResponseData(StrictModel):
    raw: str
    parsed: str | None = None
    parse_error: str | None = None

class EvaluationData(StrictModel):
    method: str
    passed: bool | None = None
    failure_type: str | None = None
    error: str | None = None
    actual: Any | None = None
    expected: Any | None = None
    execution_time_seconds: float | None = None


class PerformanceData(StrictModel):
    total_duration_ns: int | None = None
    load_duration_ns: int | None = None
    cold_load_duration_ns: int | None = None

    prompt_eval_duration_ns: int | None = None
    eval_duration_ns: int | None = None

    prompt_eval_count: int | None = None
    eval_count: int | None = None

    prompt_tokens_per_second: float | None = None
    generation_tokens_per_second: float | None = None
    total_tokens_per_second: float | None = None


class SystemSnapshot(StrictModel):
    cpu: dict[str, Any] | None = None
    ram: dict[str, Any] | None = None
    gpu: dict[str, Any] | None = None


class BenchmarkRunResult(StrictModel):
    """Complete result of one benchmark execution."""

    run_id: UUID
    experiment_id: UUID
    timestamp: datetime

    benchmark: BenchmarkInfo
    model: ModelInfo
    generation: GenerationParameters
    response: ResponseData
    evaluation: EvaluationData
    performance: PerformanceData
    system: SystemSnapshot = Field(default_factory=SystemSnapshot)