"""Benchmark model manipulation, excluding input preparation from timings.

Qwen3 uses the four-layer backend fixture with metadata-only large weights:
no pretrained weights are downloaded or materialized. Dense synthetic graphs
exercise real inline tensor I/O. ONNX has no native annotation/optimization
equivalent; those cases are explicitly marked unsupported, never timed as zero.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
QWEN3 = "test_cc_shape_inference_big_qwen3_4_layers_like"
BACKENDS = ("onnx", "onnx-light")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT)
    parser.add_argument("--n-measure", type=int, default=10)
    parser.add_argument("--n-warmup", type=int, default=2)
    parser.add_argument("--nodes", type=int, nargs="+", default=[100, 500, 2000])
    parser.add_argument("--payload-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID"))
    parser.add_argument("--machine", default=platform.platform())
    parser.add_argument(
        "--onnx-light-revision", help="Source commit when using a local source checkout"
    )
    args = parser.parse_args(argv)
    if (
        args.n_measure < 1
        or args.n_warmup < 0
        or min(args.nodes) < 1
        or args.payload_bytes < 0
        or len(set(args.nodes)) != len(args.nodes)
    ):
        parser.error(
            "Use positive unique node counts, positive repeats and nonnegative warmup/payload."
        )
    return args


def measure(prepare, operation, *, repeats, warmup):
    """Keep preparation, result destruction and statistics outside the timer."""
    samples = []
    for index in range(warmup + repeats):
        state = prepare()
        start = time.perf_counter()
        result = operation(state)
        elapsed = time.perf_counter() - start
        if index >= warmup:
            samples.append(elapsed)
        del result, state
    return {
        "samples": samples,
        "avg": statistics.mean(samples),
        "median": statistics.median(samples),
        "min": min(samples),
        "max": max(samples),
        "std": statistics.pstdev(samples),
    }


def parse_model(module, wire):
    model = module.ModelProto()
    model.ParseFromString(wire)
    return model


def build_model(backend, node_count, payload):
    """Build identical Add/Cast/Identity/Relu chains, including finalization."""
    import numpy as np
    import onnx

    shape = ["batch", 16]
    bias_array = np.full(16, 0.125, dtype=np.float32)
    if backend == "onnx-light":
        from onnx_light.onnx_core.graph_builder import GraphBuilder

        builder = GraphBuilder("chain", opsets=18)
        value = builder.inp("X", onnx.TensorProto.FLOAT, shape)
        bias = builder.init(bias_array, name="bias")
        for index in range(node_count):
            kind = ("Add", "Cast", "Identity", "Relu")[index % 4]
            inputs = [value, bias] if kind == "Add" else [value]
            attributes = {"to": onnx.TensorProto.FLOAT} if kind == "Cast" else {}
            value = getattr(builder.op, kind)(*inputs, **attributes)
        builder.out(value, onnx.TensorProto.FLOAT, shape)
        name = builder.init(payload, name="payload")
        builder.out(name, onnx.TensorProto.UINT8, list(payload.shape))
        return builder.to_onnx(ir_version=10)

    from onnx import helper, numpy_helper

    nodes = []
    value = "X"
    for index in range(node_count):
        kind = ("Add", "Cast", "Identity", "Relu")[index % 4]
        inputs = [value, "bias"] if kind == "Add" else [value]
        value = f"v{index}"
        attributes = {"to": onnx.TensorProto.FLOAT} if kind == "Cast" else {}
        nodes.append(helper.make_node(kind, inputs, [value], **attributes))
    return helper.make_model(
        helper.make_graph(
            nodes,
            "chain",
            [helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, shape)],
            [
                helper.make_tensor_value_info(value, onnx.TensorProto.FLOAT, shape),
                helper.make_tensor_value_info(
                    "payload", onnx.TensorProto.UINT8, list(payload.shape)
                ),
            ],
            initializer=[
                numpy_helper.from_array(bias_array, name="bias"),
                numpy_helper.from_array(payload, name="payload"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )


def read_metadata(model):
    """Traverse graph structure, tensor descriptors and protobuf metadata."""
    return (
        [(entry.key, entry.value) for entry in model.metadata_props],
        [
            (
                node.op_type,
                tuple(node.input),
                tuple(node.output),
                [(entry.key, entry.value) for entry in node.metadata_props],
            )
            for node in model.graph.node
        ],
        [
            (value.name, value.data_type, tuple(value.dims))
            for value in model.graph.initializer
        ],
    )


def write_metadata(model):
    for item in (model, *model.graph.node):
        del item.metadata_props[:]
        entry = item.metadata_props.add()
        entry.key, entry.value = "benchmark", "model-metadata"
    return model


def annotate(state):
    from onnx_light.onnx_core import shape_inference as si

    model, context = state
    tags, _ = si.compute_value_and_node_tags(model.graph)
    si.write_value_and_node_tags_to_metadata(model)
    si.write_inplace_reuse_to_metadata(context, model.graph, tags)
    si.write_peak_memory_to_metadata(context, model.graph)
    return model


def optimize(builder):
    from onnx_light.onnx_core.optimization import GraphGraph, standard_patterns

    GraphGraph(builder, standard_patterns()).optimize()
    return builder.to_onnx()


def collect(args):
    import numpy as np
    import onnx
    import onnx_light
    import onnx_light.onnx as light
    from onnx_light.onnx.backend import collect_test_cases_by_name
    from onnx_light.onnx_core import shape_inference as si
    from onnx_light.onnx_core.graph_builder import GraphBuilder

    cases = collect_test_cases_by_name(f"^{QWEN3}$", include_big=True)
    if len(cases) != 1:
        raise ValueError(f"Expected exactly one {QWEN3} fixture, got {len(cases)}")
    qwen = parse_model(onnx, cases[0].model.SerializeToString())
    del qwen.graph.value_info[:]
    for output in qwen.graph.output:
        output.type.tensor_type.ClearField("shape")
    # Attach the same metadata to both representations, outside measured work.
    write_metadata(qwen)
    scenarios = [("qwen3-4-layers-metadata-weights", qwen, None)]
    for count in args.nodes:
        payload = np.zeros(args.payload_bytes, dtype=np.uint8)
        model = build_model("onnx", count, payload)
        write_metadata(model)
        scenarios.append(
            (f"chain-{count}-payload-{args.payload_bytes}", model, payload)
        )

    results = []
    models = {}
    with tempfile.TemporaryDirectory(prefix="onnx-model-benchmark-") as directory:
        for scenario, canonical, payload in scenarios:
            wire = canonical.SerializeToString()
            models[scenario] = {
                "nodes": len(canonical.graph.node),
                "bytes": len(wire),
                "sha256": hashlib.sha256(wire).hexdigest(),
                "weights": "metadata-only" if payload is None else "inline",
            }
            for backend, module in (("onnx", onnx), ("onnx-light", light)):

                def fresh(module=module, wire=wire):
                    return parse_model(module, wire)

                def shape_fresh():
                    model = fresh()
                    del model.graph.value_info[:]
                    initializers = {tensor.name for tensor in model.graph.initializer}
                    for output in model.graph.output:
                        if output.name not in initializers:
                            output.type.tensor_type.ClearField("shape")
                    return model

                def record(operation, prepare, run):
                    print(f"{scenario} / {backend} / {operation}", flush=True)
                    results.append(
                        {
                            "scenario": scenario,
                            "backend": backend,
                            "operation": operation,
                            "status": "ok",
                            **measure(
                                prepare,
                                run,
                                repeats=args.n_measure,
                                warmup=args.n_warmup,
                            ),
                        }
                    )

                def unsupported(operation, reason):
                    results.append(
                        {
                            "scenario": scenario,
                            "backend": backend,
                            "operation": operation,
                            "status": "unsupported",
                            "reason": reason,
                        }
                    )

                parsed = fresh()
                if read_metadata(parsed) != read_metadata(canonical):
                    raise ValueError(
                        f"Metadata differs after parsing: {backend}/{scenario}"
                    )
                roundtrip = parse_model(onnx, parsed.SerializeToString())
                if roundtrip != canonical:
                    raise ValueError(
                        f"Model differs after roundtrip: {backend}/{scenario}"
                    )
                path = Path(directory) / f"{backend}.onnx"
                module.save_model(parsed, str(path))
                loaded = module.load_model(str(path), load_external_data=False)
                if parse_model(onnx, loaded.SerializeToString()) != canonical:
                    raise ValueError(f"File roundtrip differs: {backend}/{scenario}")

                record("metadata-read", fresh, read_metadata)
                record("metadata-write", fresh, write_metadata)
                record("serialize", fresh, lambda model: model.SerializeToString())
                record(
                    "deserialize", lambda: wire, lambda data: parse_model(module, data)
                )
                record(
                    "read-model",
                    lambda: None,
                    lambda _: module.load_model(str(path), load_external_data=False),
                )
                record(
                    "write-model",
                    fresh,
                    lambda model: module.save_model(model, str(path)),
                )
                if backend == "onnx":

                    def infer(model):
                        return onnx.shape_inference.infer_shapes(
                            model, strict_mode=True, data_prop=True
                        )
                else:

                    def infer(model):
                        si.infer_shapes_model(model)
                        return model

                inferred = infer(shape_fresh())
                if len(inferred.graph.value_info) < len(canonical.graph.node) - len(
                    canonical.graph.output
                ):
                    raise ValueError(
                        f"Incomplete shape inference: {backend}/{scenario}"
                    )
                if any(
                    not output.type.tensor_type.HasField("shape")
                    for output in inferred.graph.output
                ):
                    raise ValueError(
                        f"Missing inferred output shape: {backend}/{scenario}"
                    )
                record("shape-inference", shape_fresh, infer)
                if payload is not None:
                    built = build_model(backend, len(canonical.graph.node), payload)
                    if len(built.graph.node) != len(canonical.graph.node):
                        raise ValueError(
                            f"Builder node count differs: {backend}/{scenario}"
                        )
                    record(
                        "build-model",
                        lambda: None,
                        lambda _: build_model(
                            backend, len(canonical.graph.node), payload
                        ),
                    )
                if backend == "onnx":
                    for operation in ("graph-annotations", "optimize"):
                        unsupported(operation, "No equivalent native ONNX API")
                else:

                    def annotation_state():
                        model = fresh()
                        context = si.ShapesContext()
                        si.compute_shape_model(context, model)
                        return model, context

                    annotated = annotate(annotation_state())
                    if not any(
                        entry.key.startswith("onnx_light.")
                        for node in annotated.graph.node
                        for entry in node.metadata_props
                    ):
                        raise ValueError(f"No graph annotations generated: {scenario}")
                    record("graph-annotations", annotation_state, annotate)
                    record("optimize", lambda: GraphBuilder(fresh()), optimize)

    return {
        "run_id": args.run_id or str(uuid.uuid4()),
        "date": dt.datetime.now(dt.timezone.utc).isoformat(),
        "machine": args.machine,
        "python": platform.python_version(),
        "versions": {
            "onnx": onnx.__version__,
            "onnx-light": onnx_light.__version__,
            "numpy": np.__version__,
        },
        "onnx_light_release": os.environ.get("ONNX_LIGHT_RELEASE"),
        "onnx_light_revision": args.onnx_light_revision,
        "protocol": {
            "warmup": args.n_warmup,
            "repeats": args.n_measure,
            "unit": "seconds",
            "setup_timed": False,
        },
        "models": models,
        "results": results,
    }


def append_snapshot(path, snapshot):
    history = (
        json.loads(path.read_text())
        if path.exists()
        else {"schema_version": 1, "runs": []}
    )
    if history["schema_version"] != 1:
        raise ValueError("Unsupported model benchmark schema")
    if any(run["run_id"] == snapshot["run_id"] for run in history["runs"]):
        return False
    history["runs"].append(snapshot)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return True


def main():
    args = parse_args()
    snapshot = collect(args)
    output = args.cache_dir / "onnx-light" / "model_benchmark.json"
    added = append_snapshot(output, snapshot)
    print(
        f"{'Recorded' if added else 'Already recorded'} {snapshot['run_id']} in {output}"
    )


if __name__ == "__main__":
    main()
