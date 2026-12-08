"""Collect and persist benchmark execution results."""

import json
from pathlib import Path

from ollama_benchmark.result_schemas import BenchmarkRunResult


class ResultCollector:
    """Save benchmark results as JSON files."""

    def __init__(self, output_dir: str | Path = "results/raw"):
        self.output_dir = Path(output_dir)

    def save(self, result: BenchmarkRunResult) -> Path:
        """Save one benchmark execution and return its file path."""

        date_dir = self.output_dir / result.timestamp.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)

        file_path = date_dir / f"{result.run_id}.json"

        if file_path.exists():
            raise FileExistsError(
                f"Result already exists: {file_path}"
            )

        data = result.model_dump(mode="json")

        file_path.write_text(
            json.dumps(
                data,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return file_path