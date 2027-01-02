from __future__ import annotations

import importlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
COMBINED_RECORDERS = {
    "shape_inference": (
        "record_onnx_shape_inference_coverage",
        "onnx-light/shape_inference_coverage.json",
    ),
    "inplace": (
        "record_onnx_inplace_reuse_coverage",
        "onnx-light/inplace_reuse_coverage.json",
    ),
    "release_after": (
        "record_onnx_release_after_coverage",
        "onnx-light/release_after_coverage.json",
    ),
    "benchmark": ("record_onnx_light_benchmark", "onnx-light/benchmark.json"),
    "shape_tag": (
        "record_onnx_shape_tag_coverage",
        "onnx-light/shape_tag_coverage.json",
    ),
}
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
    "record_llama_cpp_pr_activity": (
        "45 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo ggml-org/llama.cpp",
        {"llama.cpp/pr_activity.csv", "llama.cpp/open_pulls.json"},
    ),
    "record_data_cube_pr_activity": (
        "35 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo xadupre/data-cube",
        {"data-cube/pr_activity.csv", "data-cube/open_pulls.json"},
    ),
    "record_onnx_pr_activity": (
        "7 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo onnx/onnx",
        {"onnx/pr_activity.csv", "onnx/open_pulls.json"},
    ),
    "record_onnxruntime_pr_activity": (
        "11 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo microsoft/onnxruntime",
        {"onnxruntime/pr_activity.csv", "onnxruntime/open_pulls.json"},
    ),
    "record_onnxruntime_genai_pr_activity": (
        "15 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo microsoft/onnxruntime-genai",
        {"onnxruntime-genai/pr_activity.csv", "onnxruntime-genai/open_pulls.json"},
    ),
    "record_onnxruntime_extensions_pr_activity": (
        "19 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo microsoft/onnxruntime-extensions",
        {
            "onnxruntime-extensions/pr_activity.csv",
            "onnxruntime-extensions/open_pulls.json",
        },
    ),
    "record_scikit_learn_pr_activity": (
        "29 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo scikit-learn/scikit-learn",
        {"scikit-learn/pr_activity.csv", "scikit-learn/open_pulls.json"},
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
    "record_vllm_cpp_pr_activity": (
        "32 5 * * *",
        "python -u data/scripts/record_pr_activity.py --repo localai-org/vllm.cpp",
        {"vllm.cpp/pr_activity.csv", "vllm.cpp/open_pulls.json"},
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
    "record_size_onnx_light_cuda",
    "record_size_onnx_light_kernel_images",
    "record_size_data_cube",
    "record_onnx_constant_info_coverage",
    "record_torch_coverage",
    "record_yobx_sklearn_coverage",
    "record_onnx_backend_test_coverage",
    "record_onnx_backend_node_coverage",
    "record_onnx_light_benchmark",
    "record_onnx_time",
    "record_onnx_model_benchmark",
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
    if name == "record_onnx_light_benchmark":
        assert (
            publisher["with"]["data-paths"] == "${{ needs.record.outputs.data-paths }}"
        )
        paths = {path for _, path in COMBINED_RECORDERS.values()}
    else:
        assert stage["env"]["DATA_PATHS"] == publisher["with"]["data-paths"]
        paths = set(publisher["with"]["data-paths"].splitlines())
    for pattern in paths:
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
        {
            name
            for name in RECORDERS + [item[0] for item in COMBINED_RECORDERS.values()]
            if (ROOT / "scripts" / f"{name}.py").is_file()
            and name not in {"record_onnx_time"}
        }
    )
    + [
        "record_wheel_sizes",
        "record_onnx_light_cpu_benchmark",
        "record_pr_activity",
        "record_extension_backend_coverage",
        "record_release_sizes",
    ],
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


def test_torch_coverage_installs_onnxscript_before_recording():
    workflow = yaml.safe_load((WORKFLOWS / "record_torch_coverage.yml").read_text())
    steps = workflow["jobs"]["record"]["steps"]
    install = next(
        step
        for step in steps
        if step["name"] == "Install yet-another-onnx-builder and exporter dependencies"
    )
    commands = [shlex.split(line) for line in install["run"].splitlines()]
    assert ["pip", "install", ".[torch,transformers]", "onnxscript"] in commands
    verify = ["python", "-c", "import onnxscript; print(onnxscript.__version__)"]
    assert verify in commands
    assert commands.index(verify) > commands.index(
        ["pip", "install", ".[torch,transformers]", "onnxscript"]
    )
    record = next(
        step for step in steps if step["name"] == "Record torch coverage snapshot"
    )
    assert steps.index(install) < steps.index(record)


def test_combined_onnx_light_workflow_preserves_partial_publication():
    workflow = yaml.safe_load(
        (WORKFLOWS / "record_onnx_light_benchmark.yml").read_text()
    )
    triggers = workflow.get("on", workflow.get(True))
    assert triggers["schedule"] == [{"cron": "41 7 * * 1"}]
    record = workflow["jobs"]["record"]
    steps = record["steps"]
    by_id = {step["id"]: step for step in steps if "id" in step}
    for step_id, (script, _) in COMBINED_RECORDERS.items():
        step = by_id[step_id]
        assert step["run"].strip() == f"python -u data/scripts/{script}.py"
        assert step["continue-on-error"] is True
        assert sum(script + ".py" in item.get("run", "") for item in steps) == 1
        if step_id != "benchmark":
            assert not (WORKFLOWS / f"{script}.yml").exists()
    assert by_id["shape_inference"]["if"] == (
        "${{ steps.shape_dependencies.outcome == 'success' }}"
    )
    assert by_id["benchmark"]["if"] == "${{ steps.verify_cpu.outcome == 'success' }}"
    for step_id in ("inplace", "release_after", "shape_tag"):
        assert "if" not in by_id[step_id]
    assert by_id["shape_dependencies"]["continue-on-error"] is True
    assert by_id["install_cpu"]["continue-on-error"] is True
    assert by_id["verify_cpu"]["continue-on-error"] is True
    assert by_id["verify_cpu"]["if"] == (
        "${{ steps.install_cpu.outcome == 'success' }}"
    )
    assert "onnx_ir" in by_id["shape_dependencies"]["run"]
    assert "onnx-shape-inference" in by_id["shape_dependencies"]["run"]
    assert "git+" not in by_id["shape_dependencies"]["run"]
    assert "sympy" in by_id["shape_dependencies"]["run"]
    for step_id in ("shape_dependencies", "install_cpu"):
        assert by_id[step_id]["env"]["ONNX_LIGHT_WHEEL"] == (
            "${{ steps.install_light.outputs.wheel }}"
        )
        assert '"$ONNX_LIGHT_WHEEL"' in by_id[step_id]["run"]
    assert record["outputs"]["base-revision"] == (
        "${{ steps.checkout_data.outputs.commit }}"
    )
    assert workflow["jobs"]["publish"]["with"]["base-revision"] == (
        "${{ needs.record.outputs.base-revision }}"
    )
    assert "!cancelled()" in workflow["jobs"]["publish"]["if"]
    assert (
        "needs.record.outputs.uploaded == 'success'"
        in workflow["jobs"]["publish"]["if"]
    )
    failure_report = next(
        step for step in steps if step["name"] == "Report collection failures"
    )
    for step_id in COMBINED_RECORDERS:
        assert f"steps.{step_id}.outcome != 'success'" in failure_report["if"]
    assert steps.index(failure_report) > steps.index(by_id["upload"])


@pytest.mark.parametrize(
    "failed",
    [set(), {"shape_inference", "benchmark"}, set(COMBINED_RECORDERS)],
    ids=["all-succeed", "partial-failure", "all-fail"],
)
def test_combined_workflow_stages_only_successful_collectors(tmp_path, failed):
    workflow = yaml.safe_load(
        (WORKFLOWS / "record_onnx_light_benchmark.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["record"]["steps"]
        if step["name"] == "Stage data outputs"
    )
    data = tmp_path / "data"
    (data / "scripts").mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/sync_data.py", data / "scripts/sync_data.py")
    for _, path in COMBINED_RECORDERS.values():
        output = data / path
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text('{"valid": true}\n')
    output_file = tmp_path / "github-output"
    output_file.touch()
    env = {
        **os.environ,
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output_file),
    }
    for step_id in COMBINED_RECORDERS:
        assert step["env"][step_id.upper()] == f"${{{{ steps.{step_id}.outcome }}}}"
        if step_id not in failed:
            outcome = "success"
        elif step_id == "benchmark":
            outcome = "skipped"
        else:
            outcome = "failure"
        env[step_id.upper()] = outcome
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    selected = [
        path
        for step_id, (_, path) in COMBINED_RECORDERS.items()
        if step_id not in failed
    ]
    artifact = tmp_path / "data-update"
    if not selected:
        assert output_file.read_text() == ""
        assert not artifact.exists()
    else:
        assert output_file.read_text().splitlines() == ["paths<<EOF", *selected, "EOF"]
        assert {
            path.relative_to(artifact).as_posix()
            for path in artifact.rglob("*")
            if path.is_file()
        } == set(selected)
        destination = tmp_path / "published"
        for _, path in COMBINED_RECORDERS.values():
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('{"valid": false}\n')
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/sync_data.py"),
                "apply",
                str(artifact),
                str(destination),
                "--paths",
                "\n".join(selected),
            ],
            check=True,
        )
        for _, path in COMBINED_RECORDERS.values():
            assert (destination / path).read_text() == (
                '{"valid": true}\n' if path in selected else '{"valid": false}\n'
            )


def test_publisher_does_not_run_source_builds_with_the_owner_token():
    workflow = yaml.safe_load((WORKFLOWS / "publish_data.yml").read_text())
    steps = workflow["jobs"]["publish"]["steps"]
    assert workflow["permissions"]["contents"] == "read"
    assert steps[0]["with"]["ref"] == "main"
    assert steps[0]["with"]["persist-credentials"] is False
    assert all("BOT_TOKEN" not in str(step) for step in steps[:-1])
    assert "gh api user" in steps[-1]["run"]
    assert not any("pip install" in step.get("run", "") for step in steps)
