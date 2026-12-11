"""Pydantic schemas for benchmark datasets."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    """Base model that rejects unknown fields."""

    model_config = ConfigDict(extra="forbid")


class GenerationConfig(StrictModel):
    temperature: float = Field(default=0, ge=0, le=2)
    seed: int = 42
    num_predict: int = Field(default=1024, gt=0)


class RepetitionConfig(StrictModel):
    performance: int = Field(default=3, ge=1)
    quality: int = Field(default=1, ge=1)


class DefaultsConfig(StrictModel):
    generation: GenerationConfig = Field(
        default_factory=GenerationConfig
    )
    repetitions: RepetitionConfig = Field(
        default_factory=RepetitionConfig
    )


class BenchmarkMetadata(StrictModel):
    id: str
    version: str
    description: str


class EvaluationCase(StrictModel):
    input: list[Any]
    expected_output: Any


class EvaluationRule(StrictModel):
    method: Literal[
        "exact_match",
        "contains",
        "code_execution",
        "unit_tests",
        "sql_execution",
        "human",
        "llm_judge",
    ]

    language: Literal[
        "python",
        "javascript",
        "typescript",
        "sql",
    ] | None = None

    entrypoint: str | None = None
    expected: Any | None = None
    test_cases: list[EvaluationCase] = Field(default_factory=list)
    criteria: list[str] = Field(default_factory=list)

    # External test environment
    runtime: Literal["python", "node"] | None = None
    project_template: str | None = None
    generated_files: list[str] = Field(default_factory=list)
    test_command: str | None = None

    # SQL evaluation
    engine: Literal["sqlite", "postgresql"] | None = None
    schema_file: str | None = None
    data_file: str | None = None
    expected_file: str | None = None
    query_file: str | None = None
    order_matters: bool = False

    # Execution constraints
    timeout_seconds: int = Field(default=30, gt=0)

    @model_validator(mode="after")
    def validate_evaluation(self):
        if self.method == "exact_match" and self.expected is None:
            raise ValueError("exact_match requires an expected value")

        if self.method in ("code_execution", "unit_tests"):
            if self.method == "code_execution" and not self.test_cases:
                raise ValueError("code_execution requires test_cases")

            if self.method == "unit_tests":
                required = {
                    "runtime": self.runtime,
                    "project_template": self.project_template,
                    "test_command": self.test_command,
                    "generated_files": self.generated_files,
                }

                missing = [
                    name for name, value in required.items()
                    if not value
                ]

                if missing:
                    raise ValueError(
                        f"unit_tests requires: {', '.join(missing)}"
                    )

        if self.method == "code_execution":
            if self.language not in ("python", "javascript"):
                raise ValueError(
                    "code_execution supports only python and javascript"
                )

            if not self.entrypoint:
                raise ValueError("code_execution requires an entrypoint")

        if self.method == "sql_execution":
            required = {
                "engine": self.engine,
                "schema_file": self.schema_file,
                "data_file": self.data_file,
                "expected_file": self.expected_file,
                "query_file": self.query_file,
            }

            missing = [
                name for name, value in required.items()
                if not value
            ]

            if missing:
                raise ValueError(
                    f"sql_execution requires: {', '.join(missing)}"
                )

        return self

    @field_validator("query_file")
    @classmethod
    def validate_query_file(cls, value):
        if value is None:
            return value

        path = Path(value)

        if path.is_absolute() or ".." in path.parts:
            raise ValueError("query_file must be a safe relative path")

        return value


class BenchmarkTest(StrictModel):
    id: str
    name: str
    language: Literal["fr", "en"]
    difficulty: Literal["easy", "medium", "hard"]
    type: Literal[
        "coding",
        "debugging",
        "reasoning",
        "architecture",
        "analysis",
    ]
    prompt: str = Field(min_length=1)
    evaluation: list[EvaluationRule] = Field(min_length=1)
    tags: list[str] = Field(default_factory=list)


class Dataset(StrictModel):
    id: str
    name: str
    category: Literal[
        "frontend",
        "backend",
        "database",
        "debugging",
        "quality",
        "architecture",
    ]
    tests: list[BenchmarkTest] = Field(min_length=1)


class BenchmarkFile(StrictModel):
    benchmark: BenchmarkMetadata
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    datasets: list[Dataset] = Field(min_length=1)