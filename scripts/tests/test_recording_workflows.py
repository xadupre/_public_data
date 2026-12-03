from __future__ import annotations

import importlib
from pathlib import Path
import re
import subprocess

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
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
]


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
        assert list(ROOT.glob(pattern)), pattern
    for job in workflow["jobs"].values():
        assert "github.repository == 'xadupre/_public_data'" in job["if"]
        assert "github.actor == github.repository_owner" in job["if"]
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


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name in RECORDERS
        if (ROOT / "scripts" / f"{name}.py").is_file()
        and name not in {"record_onnx_time"}
    )
    + ["record_wheel_sizes", "record_onnx_light_cpu_benchmark"],
)
def test_recorders_default_to_this_data_checkout(name):
    module = importlib.import_module(name)
    args = module.parse_args(
        ["--type", "float32"] if name == "record_onnx_light_cpu_benchmark" else []
    )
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
