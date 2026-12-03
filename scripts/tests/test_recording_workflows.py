from __future__ import annotations

import importlib
from pathlib import Path
import re
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
MIGRATED_RECORDERS = {
    "record_github_stars": (
        "51 6 * * *",
        "python -u data/scripts/record_github_stars.py --home site/index.html",
        {"github-stars.json"},
    ),
    "record_github_release_downloads": (
        "41 6 * * *",
        "python -u data/scripts/record_github_release_downloads.py --home site/index.html",
        {"github-release-downloads/index.json", "github-release-downloads/*/*/*.json"},
    ),
    "record_ollama_pr_activity": (
        "51 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo ollama/ollama",
        {"ollama/pr_activity.csv", "ollama/open_pulls.json"},
    ),
    "record_onnx_pr_activity": (
        "7 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo onnx/onnx",
        {"onnx/pr_activity.csv", "onnx/open_pulls.json"},
    ),
    "record_sglang_pr_activity": (
        "26 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo sgl-project/sglang",
        {"sglang/pr_activity.csv", "sglang/open_pulls.json"},
    ),
    "record_vllm_pr_activity": (
        "23 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo vllm-project/vllm",
        {"vllm/pr_activity.csv", "vllm/open_pulls.json"},
    ),
    "record_vscode_downloads": (
        "37 7 * * *",
        "python -u data/scripts/record_vscode_downloads.py --extensions site/assets/vscode-extensions.json",
        {"vscode-downloads.json"},
    ),
}
RECORDERS = [
    "record_size_onnx_light",
    "record_onnx_stats",
    "record_size_yobx",
    "record_pypi_downloads",
    "record_size_onnx_light_cpu",
    "record_onnx_constant_info_coverage",
    "record_torch_coverage",
    "record_yobx_sklearn_coverage",
    "record_onnx_backend_test_coverage",
    "record_onnx_shape_inference_coverage",
    "record_onnx_backend_node_coverage",
    "record_onnx_inplace_reuse_coverage",
    "record_onnx_release_after_coverage",
    "record_onnx_light_benchmark",
    "record_onnx_shape_tag_coverage",
    "record_onnx_time",
    "record_onnx_light_cpu_examples_benchmark",
] + list(MIGRATED_RECORDERS)


@pytest.mark.parametrize("name", RECORDERS)
def test_recorders_only_publish_declared_outputs_from_owner_runs(name):
    workflow = yaml.safe_load((WORKFLOWS / f"{name}.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert workflow["permissions"]["contents"] == "read"
    publisher = workflow["jobs"]["publish"]
    assert publisher["uses"] == "./.github/workflows/publish_data.yml"
    producer = workflow["jobs"][publisher["needs"]]
    stage = next(s for s in producer["steps"] if s.get("name") == "Stage data outputs")
    assert stage["env"]["DATA_PATHS"] == publisher["with"]["data-paths"]
    for pattern in publisher["with"]["data-paths"].splitlines():
        if pattern not in {"github-stars.json", "vscode-downloads.json"}:
            assert list(ROOT.glob(pattern)), pattern
    for job in workflow["jobs"].values():
        assert "github.repository == 'xadupre/_public_data'" in job["if"]
        assert "github.actor == github.repository_owner" in job["if"]
        assert "github.event_name == 'schedule'" in job["if"]
        assert "github.ref == 'refs/heads/main'" in job["if"]
        for step in job.get("steps", []):
            assert "BOT_TOKEN" not in str(step)
            assert "CACHE_DATA_SSH_KEY" not in str(step)
            assert "site/cache_data" not in str(step)
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
                assert step["with"].get("repository") != "xadupre/cache_data"
            run = step.get("run", "")
            assert "pip install -e" not in run
            for script in re.findall(r"(?:data/)?scripts/([A-Za-z0-9_]+\.py)", run):
                assert (ROOT / "scripts" / script).is_file()
            if run:
                shell = re.sub(r"\$\{\{.*?\}\}", "value", run)
                result = subprocess.run(
                    ["bash", "-n"], input=shell, capture_output=True, text=True
                )
                assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", MIGRATED_RECORDERS)
def test_new_recorders_preserve_outputs_and_reject_stale_publication(name):
    cron, command, paths = MIGRATED_RECORDERS[name]
    workflow = yaml.safe_load((WORKFLOWS / f"{name}.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["schedule"] == [{"cron": cron}]
    producer = workflow["jobs"]["record"]
    publisher = workflow["jobs"]["publish"]
    assert set(publisher["with"]["data-paths"].splitlines()) == paths
    assert any(step.get("run") == command for step in producer["steps"])
    assert producer["outputs"]["base-revision"] == (
        "${{ steps.checkout_data.outputs.commit }}"
    )
    assert publisher["with"]["base-revision"] == (
        "${{ needs.record.outputs.base-revision }}"
    )
    assert publisher["secrets"]["BOT_TOKEN"] == "${{ secrets.BOT_TOKEN }}"
    if "site/" in command:
        checkout = next(
            step
            for step in producer["steps"]
            if step.get("with", {}).get("repository") == "xadupre/xadupre.github.io"
        )
        assert checkout["with"]["path"] == "site"
        assert checkout["with"]["ref"] == "main"


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name in RECORDERS
        if (ROOT / "scripts" / f"{name}.py").is_file()
        and name not in {"record_onnx_time"}
    )
    + ["record_wheel_sizes", "record_onnx_light_cpu_benchmark", "record_pr_activity"],
)
def test_recorders_default_to_this_data_checkout(name):
    module = importlib.import_module(name)
    arguments = {
        "record_onnx_light_cpu_benchmark": ["--type", "float32"],
        "record_vscode_downloads": [
            "--extensions",
            "site/assets/vscode-extensions.json",
        ],
    }
    args = module.parse_args(arguments.get(name, []))
    assert Path(args.cache_dir) == ROOT


def test_both_comparative_benchmarks_are_migrated():
    import record_onnx_light_benchmark as backend
    import record_onnx_light_cpu_benchmark as examples

    assert {"onnxruntime", "onnx_light", "onnx_light_cpu"} <= set(
        backend.BENCHMARK_BACKENDS
    )
    assert set(examples.BENCHMARK_BACKENDS) == {"onnxruntime", "onnx_light_cpu"}
    workflow = yaml.safe_load(
        (WORKFLOWS / "record_onnx_light_cpu_examples_benchmark.yml").read_text()
    )
    triggers = workflow.get("on", workflow.get(True))
    assert len(triggers["schedule"]) == len(examples.BENCHMARK_TYPES)


def test_publisher_does_not_run_source_builds_with_the_owner_token():
    workflow = yaml.safe_load((WORKFLOWS / "publish_data.yml").read_text())
    steps = workflow["jobs"]["publish"]["steps"]
    assert workflow["permissions"]["contents"] == "read"
    assert steps[0]["with"]["ref"] == "main"
    assert steps[0]["with"]["persist-credentials"] is False
    assert all("BOT_TOKEN" not in str(step) for step in steps[:-1])
    assert "gh api user" in steps[-1]["run"]
    assert not any("pip install" in step.get("run", "") for step in steps)
