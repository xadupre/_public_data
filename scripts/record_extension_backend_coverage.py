"""Record the ONNX backend test coverage of an onnx-light kernel extension.

Two extensions are supported:

* ``onnx-light-cuda``: every backend test runs on ``GPU0`` with the CUDA
  kernels registered on the runtime context. Inputs are copied to the GPU and
  outputs back to the host. A test passes when its outputs match and at least
  one onnx-light-cuda kernel ran. It requires a visible CUDA device, so this
  collection runs on a GPU machine rather than in GitHub Actions.
* ``onnx-light-kernel-images``: the ``ImageDecoder`` backend tests run with
  onnx-light after registering the extension's image kernels on the evaluator.

Each test runs in a child process so a native crash is attributed to one test.
The snapshot is written to ``<project>/backend_test_coverage.json``, carrying
over the last date and version at which a failing test passed.

Usage::

    python scripts/record_extension_backend_coverage.py onnx-light-cuda
        [--cache-dir DIR] [--kind node,model] [--limit N]
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import traceback
from typing import Any, Callable, Dict, List, Optional

import record_onnx_backend_test_coverage as coverage


def _default_opset(model) -> int:
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            return int(opset.version)
    return 18


def _run_with_onnx_light_cuda(model) -> Callable[[List[Any]], List[Any]]:
    """Run ``model`` on ``GPU0`` and require an onnx-light-cuda kernel to run."""
    import onnx_light_cuda as olc
    from onnx_light.onnx.reference import ReferenceEvaluator
    from onnx_light.onnx_py._onnxpykernels import runtime

    if olc.device_count() == 0:
        raise RuntimeError("no CUDA device is visible")
    proto = ReferenceEvaluator._load_proto(model.SerializeToString())
    session = runtime.RuntimeSession(proto)
    input_names = coverage._model_input_names(model)
    output_names = [output.name for output in model.graph.output]
    opset = _default_opset(model)

    def _run(inputs: List[Any]) -> List[Any]:
        context = olc.make_runtime_context(opset=opset, allow_host_tensors=True)
        olc.set_kernel_usage_recording(context, True)
        for name, value in zip(input_names, inputs):
            context.put(name, olc.to_device(context, value, name), "input")
        session.run(context)
        outputs = []
        for name in output_names:
            value = context.get(name)
            if str(getattr(value, "device", "")).startswith("GPU"):
                outputs.append(olc.to_host(value))
            else:
                outputs.append(coverage._onnx_light_tensor_to_numpy(value))
        if not olc.used_kernel_names(context):
            raise RuntimeError("no onnx-light-cuda kernel ran")
        return outputs

    return _run


def _run_with_onnx_light_kernel_images(model) -> Callable[[List[Any]], List[Any]]:
    """Run ``model`` with onnx-light and the image kernels registered on it."""
    from onnx_light_kernel_images.onnx_py._imgpykernels import register_image_kernels

    run = coverage._run_with_onnx_light(model)
    register_image_kernels(run.session)
    return run


def _uses_image_decoder(test: Dict[str, Any]) -> bool:
    return any(node.op_type == "ImageDecoder" for node in test["model"].graph.node)


EXTENSIONS: Dict[str, Dict[str, Any]] = {
    "onnx-light-cuda": {
        "backend": "onnx_light_cuda",
        "factory": _run_with_onnx_light_cuda,
        "select": None,
    },
    "onnx-light-kernel-images": {
        "backend": "onnx_light_kernel_images",
        "factory": _run_with_onnx_light_kernel_images,
        "select": _uses_image_decoder,
    },
}

for _extension in EXTENSIONS.values():
    coverage._BACKEND_FACTORIES[_extension["backend"]] = _extension["factory"]


def run_extension_test(
    model: Any, data_sets: List[Any], backend: str, rtol: float, atol: float
) -> Dict[str, Any]:
    """Importing this module in the worker registers the extension factories."""
    return coverage.run_test_with_backend(
        model, data_sets, backend, rtol=rtol, atol=atol
    )


def collect_versions(backend: str) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for name in ("onnx", "onnx_light", backend, "numpy"):
        try:
            module = __import__(name)
        except Exception:  # noqa: BLE001 - best effort, optional packages
            continue
        version = getattr(module, "__version__", None)
        if version:
            versions[name] = str(version)
    return versions


def build_payload(
    project: str,
    kind: str = coverage.DEFAULT_KIND,
    limit: Optional[int] = None,
    rtol: float = coverage.DEFAULT_RTOL,
    atol: float = coverage.DEFAULT_ATOL,
    discover: Callable[[str], List[Dict[str, Any]]] = coverage.discover_node_tests,
    run_tests: Optional[Callable[..., List[Dict[str, Any]]]] = None,
    versions: Optional[Dict[str, str]] = None,
    now: Optional[dt.datetime] = None,
    previous: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the selected backend tests on ``project`` and return a snapshot."""
    extension = EXTENSIONS[project]
    backend = extension["backend"]
    tests = discover(kind)
    if extension["select"] is not None:
        tests = [test for test in tests if extension["select"](test)]
    if limit is not None and limit >= 0:
        tests = tests[:limit]
    coverage._log(f"Running {len(tests)} {kind} backend tests on {project}.")

    if run_tests is None:
        infos = coverage._run_tests_isolated(
            tests, rtol, atol, backend, run=run_extension_test
        )
    else:
        infos = run_tests(tests, rtol, atol, backend)
    now_iso = coverage._format_iso(now or dt.datetime.now(tz=dt.timezone.utc))
    version_map = collect_versions(backend) if versions is None else versions
    previous_rows = coverage._index_previous_rows(previous or {})
    totals = {backend: {"pass": 0, "fail": 0}}
    rows = []
    for test, info in zip(tests, infos):
        totals[backend]["pass" if info.get("success") else "fail"] += 1
        try:
            graph = coverage.build_graph(test["model"])
        except Exception:  # noqa: BLE001 - graph is a best-effort annotation
            graph = None
        rows.append(
            coverage._row_from_results(
                test["name"],
                {backend: info},
                previous=previous_rows.get(test["name"]),
                versions=version_map,
                now_iso=now_iso,
                tag=str(test.get("tag", "") or ""),
                graph=graph,
                backends=(backend,),
                packages={backend: backend},
            )
        )
    return {
        "backend": backend,
        "date": now_iso,
        "kind": kind,
        "project": project,
        "tolerances": {"rtol": rtol, "atol": atol},
        "totals": totals,
        "versions": version_map,
        "tests": rows,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project", nargs="?", choices=sorted(EXTENSIONS), default="onnx-light-cuda"
    )
    parser.add_argument(
        "--cache-dir",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Root directory of the JSON cache (default: %(default)s).",
    )
    parser.add_argument("--kind", default=coverage.DEFAULT_KIND)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rtol", type=float, default=coverage.DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=coverage.DEFAULT_ATOL)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    json_path = os.path.join(args.cache_dir, args.project, "backend_test_coverage.json")
    try:
        payload = build_payload(
            args.project,
            kind=args.kind,
            limit=args.limit,
            rtol=args.rtol,
            atol=args.atol,
            previous=coverage.load_previous_payload(json_path),
        )
    except Exception as exc:  # noqa: BLE001
        coverage._log(f"ERROR: failed to record {args.project} backend coverage: {exc}")
        traceback.print_exc()
        return 1
    if not payload["tests"]:
        coverage._log(f"ERROR: no backend test selected for {args.project}.")
        return 1
    coverage.write_payload(json_path, payload)
    coverage._log(
        f"Wrote {len(payload['tests'])} test entries to {json_path} "
        f"(totals={payload['totals']})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
