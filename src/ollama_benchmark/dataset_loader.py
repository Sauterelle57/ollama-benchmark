"""Load and validate benchmark datasets."""

from pathlib import Path

import yaml
from pydantic import ValidationError

from ollama_benchmark.schemas import BenchmarkFile


class DatasetLoader:
    """Load and validate YAML benchmark datasets."""

    def load(self, path: str | Path) -> BenchmarkFile:
        """Load a YAML file and validate its content."""
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

        if not isinstance(data, dict):
            raise ValueError("Dataset must contain a YAML object.")

        try:
            return BenchmarkFile.model_validate(data)
        except ValidationError as error:
            raise ValueError(
                f"Invalid benchmark dataset:\n{error}"
            ) from error