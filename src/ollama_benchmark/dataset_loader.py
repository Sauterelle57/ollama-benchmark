"""Load and validate benchmark datasets."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from ollama_benchmark.schemas import BenchmarkFile


class DatasetLoader:
    """Load and validate YAML benchmark datasets."""

    def load(self, path: str | Path) -> BenchmarkFile:
        """Load, validate and check referenced files."""
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if not isinstance(data, dict):
            raise ValueError("Dataset must contain a YAML object.")

        try:
            benchmark = BenchmarkFile.model_validate(data)
        except ValidationError as error:
            raise ValueError(
                f"Invalid benchmark dataset:\n{error}"
            ) from error

        self._validate_referenced_paths(benchmark, path)

        return benchmark

    def _validate_referenced_paths(
        self,
        benchmark: BenchmarkFile,
        dataset_path: Path,
    ) -> None:
        """Check that all referenced files and directories exist."""
        base_dir = dataset_path.resolve().parent
        errors = []

        for dataset in benchmark.datasets:
            for test in dataset.tests:
                for rule in test.evaluation:
                    references = [
                        (rule.project_template, "directory"),
                        (rule.schema_file, "file"),
                        (rule.data_file, "file"),
                        (rule.expected_file, "file"),
                    ]

                    for value, expected_type in references:
                        if value is None:
                            continue

                        reference = Path(value)

                        if reference.is_absolute():
                            errors.append(
                                f"Absolute path is not allowed: {value}"
                            )
                            continue

                        target = (base_dir / reference).resolve()

                        if not target.is_relative_to(base_dir):
                            errors.append(
                                f"Path escapes dataset directory: {value}"
                            )
                            continue

                        if expected_type == "directory" and not target.is_dir():
                            errors.append(
                                f"Directory not found: {value}"
                            )

                        if expected_type == "file" and not target.is_file():
                            errors.append(
                                f"File not found: {value}"
                            )

        if errors:
            details = "\n".join(f"- {error}" for error in errors)
            raise ValueError(
                f"Invalid benchmark references:\n{details}"
            )