import json

import pytest

from ollama_benchmark.node_project_executor import NodeProjectExecutor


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