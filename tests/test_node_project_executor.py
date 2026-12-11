import json
from pathlib import Path

import pytest

from ollama_benchmark.node_project_executor import NodeProjectExecutor
from ollama_benchmark.schemas import EvaluationRule


@pytest.fixture
def executor():
    return NodeProjectExecutor()


@pytest.fixture
def template_dir(tmp_path):
    template = tmp_path / "templates" / "typescript"
    (template / "src").mkdir(parents=True)
    (template / "tests").mkdir()

    (template / "package.json").write_text(
        '{"name": "test-project"}',
        encoding="utf-8",
    )

    (template / "tests" / "solution.test.ts").write_text(
        "test placeholder",
        encoding="utf-8",
    )

    return template


def test_resolve_template(executor, tmp_path, template_dir):
    result = executor._resolve_template(
        dataset_dir=tmp_path,
        project_template="templates/typescript",
    )

    assert result == template_dir


def test_resolve_template_rejects_path_traversal(
    executor,
    tmp_path,
):
    with pytest.raises(ValueError):
        executor._resolve_template(
            dataset_dir=tmp_path,
            project_template="../outside",
        )


def test_prepare_workspace(executor, template_dir, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    response = json.dumps({
        "src/solution.ts": "export function add(a: number, b: number) { return a + b; }"
    })

    executor._prepare_workspace(
        template_dir=template_dir,
        workspace_dir=workspace,
        response=response,
        generated_files=["src/solution.ts"],
    )

    assert (workspace / "package.json").exists()
    assert (workspace / "tests" / "solution.test.ts").exists()
    assert (workspace / "src" / "solution.ts").exists()
    assert (workspace / "src" / "solution.ts").read_text() == (
        "export function add(a: number, b: number) { return a + b; }"
    )
    assert workspace.stat().st_mode & 0o777 == 0o755


def test_prepare_workspace_rejects_path_traversal(
    executor,
    template_dir,
    tmp_path,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    response = json.dumps({
        "../outside.ts": "malicious content"
    })

    with pytest.raises(ValueError):
        executor._prepare_workspace(
            template_dir=template_dir,
            workspace_dir=workspace,
            response=response,
            generated_files=["../outside.ts"],
        )


def test_evaluate_typescript_project(executor, tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    dataset_dir = project_root / "datasets"

    rule = EvaluationRule(
        method="unit_tests",
        language="typescript",
        runtime="node",
        project_template="templates/typescript",
        generated_files=["src/solution.ts"],
        test_command="npm test && npm run typecheck",
        timeout_seconds=30,
    )

    response = json.dumps({
        "src/solution.ts": (
            "export function add(a: number, b: number): number { "
            "return a + b; }"
        )
    })

    result = executor.evaluate(
        rule=rule,
        dataset_dir=dataset_dir,
        workspace_dir=tmp_path / "workspace",
        response=response,
    )

    assert result.passed is True
    assert result.failure_type is None
    assert result.actual["returncode"] == 0
    assert result.execution_time_seconds > 0