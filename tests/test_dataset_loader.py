"""Tests for the benchmark dataset loader."""

import pytest
import yaml

from ollama_benchmark.dataset_loader import DatasetLoader


def test_load_valid_dataset():
    loader = DatasetLoader()
    benchmark = loader.load("datasets/benchmark.yaml")

    assert benchmark.benchmark.id == "ollama-model-benchmark"
    assert benchmark.benchmark.version == "1.0"
    assert len(benchmark.datasets) == 4
    assert benchmark.datasets[0].id == "python"
    assert benchmark.datasets[1].id == "sql"
    assert benchmark.datasets[2].id == "javascript"
    assert benchmark.datasets[3].id == "typescript"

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

    with pytest.raises(yaml.YAMLError):
        loader.load(dataset_file)


def test_load_validates_existing_project_template(tmp_path):
    from ollama_benchmark.dataset_loader import DatasetLoader

    fixtures = tmp_path / "fixtures" / "react" / "counter"
    fixtures.mkdir(parents=True)

    dataset = tmp_path / "benchmark.yaml"
    dataset.write_text(
        """
benchmark:
  id: test
  version: "1.0"
  description: Test
datasets:
  - id: react
    name: React
    category: frontend
    tests:
      - id: react_001
        name: Counter
        language: en
        difficulty: easy
        type: coding
        prompt: Create a counter.
        evaluation:
          - method: unit_tests
            runtime: node
            project_template: fixtures/react/counter
            generated_files:
              - src/Counter.tsx
            test_command: npx vitest run
""",
        encoding="utf-8",
    )

    result = DatasetLoader().load(dataset)

    assert result.datasets[0].tests[0].id == "react_001"


def test_load_rejects_missing_project_template(tmp_path):
    from ollama_benchmark.dataset_loader import DatasetLoader

    dataset = tmp_path / "benchmark.yaml"
    dataset.write_text(
        """
benchmark:
  id: test
  version: "1.0"
  description: Test
datasets:
  - id: react
    name: React
    category: frontend
    tests:
      - id: react_001
        name: Counter
        language: en
        difficulty: easy
        type: coding
        prompt: Create a counter.
        evaluation:
          - method: unit_tests
            runtime: node
            project_template: fixtures/missing
            generated_files:
              - src/Counter.tsx
            test_command: npx vitest run
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Directory not found"):
        DatasetLoader().load(dataset)


def test_load_rejects_path_outside_dataset_directory(tmp_path):
    from ollama_benchmark.dataset_loader import DatasetLoader

    dataset = tmp_path / "benchmark.yaml"
    dataset.write_text(
        """
benchmark:
  id: test
  version: "1.0"
  description: Test
datasets:
  - id: sql
    name: SQL
    category: database
    tests:
      - id: sql_001
        name: Query
        language: en
        difficulty: easy
        type: coding
        prompt: Write a query.
        evaluation:
          - method: sql_execution
            engine: sqlite
            schema_file: ../outside.sql
            data_file: data.sql
            expected_file: expected.json
            query_file: query.sql
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Path escapes"):
        DatasetLoader().load(dataset)