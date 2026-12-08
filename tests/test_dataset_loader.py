"""Tests for the benchmark dataset loader."""

import pytest

from ollama_benchmark.dataset_loader import DatasetLoader


def test_load_valid_dataset():
    loader = DatasetLoader()
    benchmark = loader.load("datasets/benchmark.yaml")

    assert benchmark.benchmark.id == "ollama-model-benchmark"
    assert benchmark.benchmark.version == "1.0"
    assert len(benchmark.datasets) == 1

    test = benchmark.datasets[0].tests[0]

    assert test.id == "py_001"
    assert test.language == "en"
    assert test.evaluation[0].method == "code_execution"


def test_load_missing_file():
    loader = DatasetLoader()

    with pytest.raises(FileNotFoundError):
        loader.load("datasets/unknown.yaml")


def test_load_invalid_yaml_structure(tmp_path):
    dataset_file = tmp_path / "invalid.yaml"
    dataset_file.write_text(
        "invalid: true",
        encoding="utf-8",
    )

    loader = DatasetLoader()

    with pytest.raises(ValueError, match="Invalid benchmark dataset"):
        loader.load(dataset_file)


def test_load_malformed_yaml(tmp_path):
    dataset_file = tmp_path / "malformed.yaml"
    dataset_file.write_text(
        "benchmark: [invalid yaml structure",
        encoding="utf-8",
    )

    loader = DatasetLoader()

    with pytest.raises(Exception):
        loader.load(dataset_file)