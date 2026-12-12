"""Tests for benchmark report generation."""

import csv
from uuid import UUID

from ollama_benchmark.report_generator import ReportGenerator

EXPERIMENT_ID = UUID("09fd8108-2651-42be-aa2a-4c634ccdbff5")


def test_load_results():
    generator = ReportGenerator()

    results = generator.load_results(EXPERIMENT_ID)

    assert len(results) == 9
    assert all(result.experiment_id == EXPERIMENT_ID for result in results)


def test_load_results_are_sorted():
    generator = ReportGenerator()

    results = generator.load_results(EXPERIMENT_ID)

    timestamps = [result.timestamp for result in results]

    assert timestamps == sorted(timestamps)


def test_load_results_unknown_experiment():
    generator = ReportGenerator()

    unknown_id = UUID("00000000-0000-0000-0000-000000000000")

    try:
        generator.load_results(unknown_id)
    except ValueError as error:
        assert "No results found" in str(error)
    else:
        raise AssertionError("Expected ValueError")


def test_calculate_statistics():
    generator = ReportGenerator()
    results = generator.load_results(EXPERIMENT_ID)

    stats = generator.calculate_statistics(results)

    assert stats["total_runs"] == 9
    assert stats["passed"] == 8
    assert stats["failed"] == 1
    assert stats["not_evaluated"] == 0
    assert round(stats["success_rate"], 2) == 88.89

    assert stats["average_generation_tokens_per_second"] is not None
    assert stats["average_prompt_tokens_per_second"] is not None

    assert stats["datasets"]["python"]["passed"] == 5
    assert stats["datasets"]["sql"]["failed"] == 1
    assert stats["datasets"]["javascript"]["passed"] == 2
    assert stats["datasets"]["typescript"]["passed"] == 1


def test_generate_markdown():
    generator = ReportGenerator()
    results = generator.load_results(EXPERIMENT_ID)

    report = generator.generate_markdown(results)

    assert "# Benchmark Comparison Report" in report
    assert "## Experiment" in report
    assert "## Model Comparison" in report
    assert "## Results by Dataset" in report
    assert "## System Resources" in report
    assert "## Failed Tests" in report

    assert "| gemma4:latest |" in report
    assert "| gemma4:latest | 9 | 8 | 1 | 88.89% |" in report
    assert "88.89%" in report

    assert "sql_001" in report
    assert "schema_mismatch" in report


def test_save_report(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)

    report_path = generator.save_report(EXPERIMENT_ID)

    assert report_path.exists()
    assert report_path.name == "report.md"
    assert report_path.parent.name == str(EXPERIMENT_ID)

    content = report_path.read_text(encoding="utf-8")

    assert "# Benchmark Comparison Report" in content
    assert "## Model Comparison" in content
    assert "gemma4:latest" in content


def test_generate_markdown_includes_system_resources():
    generator = ReportGenerator()
    results = generator.load_results(EXPERIMENT_ID)

    report = generator.generate_markdown(results)

    assert "## System Resources" in report
    assert "| CPU usage |" in report
    assert "| RAM usage |" in report
    assert "| GPU usage |" in report
    assert "| VRAM usage |" in report
    assert "| GPU temperature |" in report


def test_export_csv(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)

    csv_path = generator.export_csv(EXPERIMENT_ID)

    assert csv_path.exists()
    assert csv_path.name == "results.csv"
    assert csv_path.parent.name == str(EXPERIMENT_ID)

    with csv_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    assert len(rows) == 9

    assert rows[0]["experiment_id"] == str(EXPERIMENT_ID)
    assert rows[0]["model"] == "gemma4:latest"
    assert rows[0]["dataset"] == "python"

    assert rows[0]["passed"] == "True"
    assert rows[0]["generation_tokens_per_second"] != ""

    failed_rows = [row for row in rows if row["passed"] == "False"]

    assert len(failed_rows) == 1
    assert failed_rows[0]["test_id"] == "sql_001"
    assert failed_rows[0]["failure_type"] == "schema_mismatch"


def test_export_csv_includes_parse_error(tmp_path, monkeypatch):
    generator = ReportGenerator(output_dir=tmp_path)
    results = generator.load_results(EXPERIMENT_ID)

    results[0].response.parse_error = "Unexpected generated files: ['src/add.ts']"

    monkeypatch.setattr(
        generator,
        "load_results",
        lambda experiment_id: results,
    )

    csv_path = generator.export_csv(EXPERIMENT_ID)

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert "parse_error" in rows[0]
    assert (
        rows[0]["parse_error"]
        == "Unexpected generated files: ['src/add.ts']"
    )
    assert rows[1]["parse_error"] == ""


def test_export_csv_includes_cold_load_duration(tmp_path, monkeypatch):
    generator = ReportGenerator(output_dir=tmp_path)
    results = generator.load_results(EXPERIMENT_ID)

    results[0].performance.cold_load_duration_ns = 2_500_000_000

    monkeypatch.setattr(
        generator,
        "load_results",
        lambda experiment_id: results,
    )

    csv_path = generator.export_csv(EXPERIMENT_ID)

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert rows[0]["cold_load_duration_seconds"] == "2.5"
    assert rows[1]["cold_load_duration_seconds"] == ""


def test_calculate_statistics_counts_cold_load_once_per_model():
    generator = ReportGenerator()
    results = generator.load_results(EXPERIMENT_ID)

    for result in results:
        result.performance.cold_load_duration_ns = 2_000_000_000

    results[0].performance.cold_load_duration_ns = 3_000_000_000

    stats = generator.calculate_statistics(results)

    assert stats["average_cold_load_duration_seconds"] == 3.0


def test_generate_markdown_compares_multiple_models():
    generator = ReportGenerator()
    original_results = generator.load_results(EXPERIMENT_ID)

    second_model_results = [
        result.model_copy(
            deep=True,
            update={
                "model": result.model.model_copy(
                    update={
                        "name": "qwen3.5:9b",
                        "digest": "qwen-digest",
                    }
                ),
                "evaluation": result.evaluation.model_copy(
                    update={"passed": True, "failure_type": None, "error": None}
                ),
            },
        )
        for result in original_results
    ]

    results = original_results + second_model_results

    report = generator.generate_markdown(results)

    assert "# Benchmark Comparison Report" in report
    assert "gemma4:latest" in report
    assert "qwen3.5:9b" in report
    assert "## Model Comparison" in report
    assert "## Results by Dataset" in report
    assert "## Failed Tests" in report


def test_calculate_model_statistics():
    generator = ReportGenerator()
    original_results = generator.load_results(EXPERIMENT_ID)

    second_model_results = [
        result.model_copy(
            deep=True,
            update={
                "model": result.model.model_copy(
                    update={"name": "qwen3.5:9b", "digest": "qwen-digest"}
                ),
                "evaluation": result.evaluation.model_copy(
                    update={"passed": True, "failure_type": None, "error": None}
                ),
            },
        )
        for result in original_results
    ]

    stats = generator.calculate_model_statistics(
        original_results + second_model_results
    )

    assert stats["gemma4:latest"]["total_runs"] == 9
    assert stats["gemma4:latest"]["passed"] == 8

    assert stats["qwen3.5:9b"]["total_runs"] == 9
    assert stats["qwen3.5:9b"]["passed"] == 9


def test_generate_markdown_includes_parse_error(tmp_path):
    generator = ReportGenerator(output_dir=tmp_path)
    results = generator.load_results(EXPERIMENT_ID)

    failed_result = next(
        result for result in results
        if result.evaluation.passed is False
    )
    failed_result.response.parse_error = (
        "Unexpected generated files: ['src/add.ts']"
    )

    report = generator.generate_markdown(results)

    assert "**Parse error:**" in report
    assert "Unexpected generated files: ['src/add.ts']" in report

