"""Generate reports from benchmark execution results."""

import csv
import json
from pathlib import Path
from uuid import UUID

from ollama_benchmark.result_schemas import BenchmarkRunResult


class ReportGenerator:
    """Generate Markdown reports from benchmark results."""

    def __init__(
        self,
        results_dir: str | Path = "results/raw",
        output_dir: str | Path = "results/reports",
    ):
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)

    def load_results(
        self,
        experiment_id: str | UUID,
    ) -> list[BenchmarkRunResult]:
        """Load all results belonging to an experiment."""

        experiment_id = UUID(str(experiment_id))
        results = []

        for file_path in self.results_dir.glob("*/*.json"):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                result = BenchmarkRunResult.model_validate(data)
            except (json.JSONDecodeError, ValueError):
                continue

            if result.experiment_id == experiment_id:
                results.append(result)

        if not results:
            raise ValueError(
                f"No results found for experiment '{experiment_id}'."
            )

        return sorted(results, key=lambda result: result.timestamp)

    def calculate_statistics(
        self,
        results: list[BenchmarkRunResult],
    ) -> dict:
        """Calculate aggregate benchmark statistics."""

        total_runs = len(results)
        passed = sum(result.evaluation.passed is True for result in results)
        failed = sum(result.evaluation.passed is False for result in results)
        not_evaluated = total_runs - passed - failed

        generation_speeds = [
            result.performance.generation_tokens_per_second
            for result in results
            if result.performance.generation_tokens_per_second is not None
        ]

        prompt_speeds = [
            result.performance.prompt_tokens_per_second
            for result in results
            if result.performance.prompt_tokens_per_second is not None
        ]

        datasets = {}

        for result in results:
            dataset_id = result.benchmark.dataset_id

            if dataset_id not in datasets:
                datasets[dataset_id] = {
                    "total": 0,
                    "passed": 0,
                    "failed": 0,
                    "not_evaluated": 0,
                }

            stats = datasets[dataset_id]
            stats["total"] += 1

            if result.evaluation.passed is True:
                stats["passed"] += 1
            elif result.evaluation.passed is False:
                stats["failed"] += 1
            else:
                stats["not_evaluated"] += 1

        cold_load_durations = {}

        for result in results:
            duration = result.performance.cold_load_duration_ns

            if duration is not None:
                model_key = (result.model.name, result.model.digest)
                cold_load_durations.setdefault(model_key, duration)

        average_cold_load_duration_seconds = (
            sum(cold_load_durations.values())
            / len(cold_load_durations)
            / 1e9
            if cold_load_durations
            else None
        )

        return {
            "total_runs": total_runs,
            "passed": passed,
            "failed": failed,
            "not_evaluated": not_evaluated,
            "success_rate": passed / total_runs * 100 if total_runs else 0,
            "average_generation_tokens_per_second": (
                sum(generation_speeds) / len(generation_speeds)
                if generation_speeds
                else None
            ),
            "average_prompt_tokens_per_second": (
                sum(prompt_speeds) / len(prompt_speeds)
                if prompt_speeds
                else None
            ),
            "average_cold_load_duration_seconds": (
                average_cold_load_duration_seconds
            ),
            "datasets": datasets,
        }

    def calculate_model_statistics(
        self,
        results: list[BenchmarkRunResult],
    ) -> dict[str, dict]:
        """Calculate benchmark statistics independently for each model."""

        models = {}

        for result in results:
            model_key = result.model.name
            models.setdefault(model_key, []).append(result)

        return {
            model_name: self.calculate_statistics(model_results)
            for model_name, model_results in sorted(models.items())
        }

    @staticmethod
    def _format_rate(value: float | None) -> str:
        """Format a token generation rate."""
        if value is None:
            return "N/A"
        return f"{value:.2f} tokens/s"

    @staticmethod
    def _format_percentage(value: float) -> str:
        """Format a percentage."""
        return f"{value:.2f}%"

    def generate_markdown(
        self,
        results: list[BenchmarkRunResult],
    ) -> str:
        """Generate a Markdown comparison report."""

        if not results:
            raise ValueError("Cannot generate a report without results.")

        models = self.calculate_model_statistics(results)
        first = results[0]

        lines = [
            "# Benchmark Comparison Report",
            "",
            "## Experiment",
            "",
            f"- **Experiment ID:** `{first.experiment_id}`",
            f"- **Benchmark:** {first.benchmark.name}",
            f"- **Version:** {first.benchmark.version}",
            f"- **Date:** {first.timestamp:%Y-%m-%d}",
            f"- **Models tested:** {len(models)}",
            "",
            "## Model Comparison",
            "",
            "| Model | Tests | Passed | Failed | Success rate | Generation speed | Prompt speed | Cold load |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]

        for model_name, stats in models.items():
            cold_load = stats["average_cold_load_duration_seconds"]

            lines.append(
                f"| {model_name} "
                f"| {stats['total_runs']} "
                f"| {stats['passed']} "
                f"| {stats['failed']} "
                f"| {self._format_percentage(stats['success_rate'])} "
                f"| {self._format_rate(stats['average_generation_tokens_per_second'])} "
                f"| {self._format_rate(stats['average_prompt_tokens_per_second'])} "
                f"| {f'{cold_load:.2f}s' if cold_load is not None else 'N/A'} |"
            )

        lines.extend(["", "## Results by Dataset", ""])

        for model_name, stats in models.items():
            lines.extend(
                [
                    f"### {model_name}",
                    "",
                    "| Dataset | Total | Passed | Failed | Not evaluated | Success rate |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )

            for dataset_id, dataset_stats in sorted(stats["datasets"].items()):
                success_rate = (
                    dataset_stats["passed"] / dataset_stats["total"] * 100
                    if dataset_stats["total"]
                    else 0
                )

                lines.append(
                    f"| {dataset_id} "
                    f"| {dataset_stats['total']} "
                    f"| {dataset_stats['passed']} "
                    f"| {dataset_stats['failed']} "
                    f"| {dataset_stats['not_evaluated']} "
                    f"| {success_rate:.2f}% |"
                )

            lines.append("")

        lines.extend(["## System Resources", ""])

        for model_name, model_results in sorted(
            self._group_results_by_model(results).items()
        ):
            system_stats = self._calculate_system_statistics(model_results)

            lines.extend(
                [
                    f"### {model_name}",
                    "",
                    "| Metric | Average | Maximum |",
                    "|---|---:|---:|",
                    (
                        f"| CPU usage | "
                        f"{self._format_percentage(system_stats['cpu_avg_percent']) if system_stats['cpu_avg_percent'] is not None else 'N/A'} | "
                        f"{self._format_percentage(system_stats['cpu_max_percent']) if system_stats['cpu_max_percent'] is not None else 'N/A'} |"
                    ),
                    (
                        f"| RAM usage | "
                        f"{f'{system_stats['ram_avg_used_gb']:.2f} GB' if system_stats['ram_avg_used_gb'] is not None else 'N/A'} | "
                        f"{f'{system_stats['ram_max_used_gb']:.2f} GB' if system_stats['ram_max_used_gb'] is not None else 'N/A'} |"
                    ),
                    (
                        f"| GPU usage | "
                        f"{self._format_percentage(system_stats['gpu_avg_utilization_percent']) if system_stats['gpu_avg_utilization_percent'] is not None else 'N/A'} | "
                        f"{self._format_percentage(system_stats['gpu_max_utilization_percent']) if system_stats['gpu_max_utilization_percent'] is not None else 'N/A'} |"
                    ),
                    (
                        f"| VRAM usage | N/A | "
                        f"{f'{system_stats['gpu_max_vram_used_gb']:.2f} GB' if system_stats['gpu_max_vram_used_gb'] is not None else 'N/A'} |"
                    ),
                    (
                        f"| GPU temperature | N/A | "
                        f"{f'{system_stats['gpu_max_temperature_c']:.1f} °C' if system_stats['gpu_max_temperature_c'] is not None else 'N/A'} |"
                    ),
                    "",
                ]
            )

        lines.extend(["## Failed Tests", ""])

        failed_results = [
            result for result in results if result.evaluation.passed is False
        ]

        if not failed_results:
            lines.append("No failed tests. 🎉")
        else:
            for result in failed_results:
                lines.extend(
                    [
                        (
                            f"### {result.model.name} — "
                            f"{result.benchmark.test_id}: "
                            f"{result.benchmark.test_name}"
                        ),
                        "",
                        f"- **Dataset:** {result.benchmark.dataset_id}",
                        (
                            f"- **Failure type:** "
                            f"{result.evaluation.failure_type or 'N/A'}"
                        ),
                        f"- **Error:** {result.evaluation.error or 'N/A'}",
                    ]
                )

                if result.response.parse_error:
                    lines.append(
                        f"- **Parse error:** {result.response.parse_error}"
                    )

                lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    @staticmethod
    def _group_results_by_model(
        results: list[BenchmarkRunResult],
    ) -> dict[str, list[BenchmarkRunResult]]:
        """Group benchmark results by model name."""

        grouped = {}

        for result in results:
            grouped.setdefault(result.model.name, []).append(result)

        return dict(sorted(grouped.items()))

    def save_report(
        self,
        experiment_id: str | UUID,
    ) -> Path:
        """Generate and save a Markdown report for an experiment."""

        results = self.load_results(experiment_id)
        report = self.generate_markdown(results)

        report_dir = self.output_dir / str(UUID(str(experiment_id)))
        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / "report.md"
        report_path.write_text(report, encoding="utf-8")

        return report_path

    @staticmethod
    def _calculate_system_statistics(
        results: list[BenchmarkRunResult],
    ) -> dict:
        """Calculate aggregate system resource statistics."""

        cpu_avg = []
        cpu_max = []
        ram_avg = []
        ram_max = []
        gpu_avg = []
        gpu_max = []
        vram_max = []
        gpu_temp_max = []

        for result in results:
            system = result.system

            if system.cpu:
                if system.cpu.get("avg_percent") is not None:
                    cpu_avg.append(system.cpu["avg_percent"])
                if system.cpu.get("max_percent") is not None:
                    cpu_max.append(system.cpu["max_percent"])

            if system.ram:
                if system.ram.get("avg_used_gb") is not None:
                    ram_avg.append(system.ram["avg_used_gb"])
                if system.ram.get("max_used_gb") is not None:
                    ram_max.append(system.ram["max_used_gb"])

            if system.gpu and system.gpu.get("devices"):
                for device in system.gpu["devices"]:
                    if device.get("avg_utilization_percent") is not None:
                        gpu_avg.append(device["avg_utilization_percent"])
                    if device.get("max_utilization_percent") is not None:
                        gpu_max.append(device["max_utilization_percent"])
                    if device.get("max_vram_used_gb") is not None:
                        vram_max.append(device["max_vram_used_gb"])
                    if device.get("max_temperature_c") is not None:
                        gpu_temp_max.append(device["max_temperature_c"])

        def average(values):
            return sum(values) / len(values) if values else None

        def maximum(values):
            return max(values) if values else None

        return {
            "cpu_avg_percent": average(cpu_avg),
            "cpu_max_percent": maximum(cpu_max),
            "ram_avg_used_gb": average(ram_avg),
            "ram_max_used_gb": maximum(ram_max),
            "gpu_avg_utilization_percent": average(gpu_avg),
            "gpu_max_utilization_percent": maximum(gpu_max),
            "gpu_max_vram_used_gb": maximum(vram_max),
            "gpu_max_temperature_c": maximum(gpu_temp_max),
        }

    def export_csv(
        self,
        experiment_id: str | UUID,
    ) -> Path:
        """Export benchmark results as a CSV file."""

        results = self.load_results(experiment_id)

        experiment_dir = self.output_dir / str(UUID(str(experiment_id)))
        experiment_dir.mkdir(parents=True, exist_ok=True)

        csv_path = experiment_dir / "results.csv"

        fieldnames = [
            "experiment_id",
            "timestamp",
            "model",
            "model_digest",
            "dataset",
            "test_id",
            "test_name",
            "language",
            "difficulty",
            "passed",
            "failure_type",
            "error",
            "parse_error",
            "generation_tokens_per_second",
            "prompt_tokens_per_second",
            "cold_load_duration_seconds",
            "cpu_avg_percent",
            "ram_avg_used_gb",
            "gpu_avg_percent",
            "vram_max_used_gb",
            "gpu_max_temperature_c",
        ]

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for result in results:
                system = self._calculate_system_statistics([result])

                writer.writerow(
                    {
                        "experiment_id": str(result.experiment_id),
                        "timestamp": result.timestamp.isoformat(),
                        "model": result.model.name,
                        "model_digest": result.model.digest,
                        "dataset": result.benchmark.dataset_id,
                        "test_id": result.benchmark.test_id,
                        "test_name": result.benchmark.test_name,
                        "language": result.benchmark.language,
                        "difficulty": result.benchmark.difficulty,
                        "passed": result.evaluation.passed,
                        "failure_type": result.evaluation.failure_type,
                        "error": result.evaluation.error,
                        "parse_error": result.response.parse_error,
                        "generation_tokens_per_second": (
                            result.performance.generation_tokens_per_second
                        ),
                        "prompt_tokens_per_second": (
                            result.performance.prompt_tokens_per_second
                        ),
                        "cold_load_duration_seconds": (
                            result.performance.cold_load_duration_ns / 1e9
                            if result.performance.cold_load_duration_ns is not None
                            else None
                        ),
                        "cpu_avg_percent": system["cpu_avg_percent"],
                        "ram_avg_used_gb": system["ram_avg_used_gb"],
                        "gpu_avg_percent": system[
                            "gpu_avg_utilization_percent"
                        ],
                        "vram_max_used_gb": system["gpu_max_vram_used_gb"],
                        "gpu_max_temperature_c": system[
                            "gpu_max_temperature_c"
                        ],
                    }
                )

        return csv_path

