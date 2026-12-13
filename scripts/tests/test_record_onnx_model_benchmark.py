import json

import pytest

from record_onnx_model_benchmark import (
    BACKENDS,
    append_snapshot,
    build_model,
    collect,
    measure,
    parse_args,
    parse_model,
    read_metadata,
)


def test_measure_prepares_fresh_input_outside_timing():
    states = []

    def prepare():
        state = []
        states.append(state)
        return state

    def operation(state):
        assert state == []
        state.append("modified")

    result = measure(prepare, operation, repeats=3, warmup=2)
    assert len(states) == 5
    assert len({id(state) for state in states}) == 5
    assert len(result["samples"]) == 3
    assert result["min"] <= result["median"] <= result["max"]


def test_history_preserves_runs_and_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "onnx-light/model_benchmark.json"
    assert append_snapshot(path, {"run_id": "first", "results": [1]})
    assert append_snapshot(path, {"run_id": "second", "results": [2]})
    before = path.read_bytes()
    assert not append_snapshot(path, {"run_id": "first", "results": []})
    assert path.read_bytes() == before
    assert [run["run_id"] for run in json.loads(before)["runs"]] == ["first", "second"]
    path.write_text('{"schema_version": 2, "runs": []}')
    with pytest.raises(ValueError, match="schema"):
        append_snapshot(path, {"run_id": "third"})


@pytest.mark.parametrize(
    "arguments",
    [
        ["--n-measure", "0"],
        ["--n-warmup", "-1"],
        ["--nodes", "0"],
        ["--nodes", "4", "4"],
        ["--payload-bytes", "-1"],
    ],
)
def test_invalid_measurement_parameters(arguments):
    with pytest.raises(SystemExit):
        parse_args(arguments)


def require_runtimes():
    pytest.importorskip("onnx")
    pytest.importorskip("onnx_light.onnx_core.graph_builder")


@pytest.mark.parametrize("payload_size", [0, 3, 64])
def test_builders_and_optimizer_preserve_computation(payload_size):
    require_runtimes()
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator
    from onnx_light.onnx_core.graph_builder import GraphBuilder
    from record_onnx_model_benchmark import optimize

    payload = np.zeros(payload_size, dtype=np.uint8)
    feeds = {"X": np.linspace(-1, 1, 32, dtype=np.float32).reshape(2, 16)}
    outputs = []
    for backend in BACKENDS:
        built = build_model(backend, 12, payload)
        candidates = [built]
        if backend == "onnx-light":
            candidates.append(optimize(GraphBuilder(built)))
            assert sum(
                node.op_type == "Cast" for node in candidates[-1].graph.node
            ) < sum(node.op_type == "Cast" for node in built.graph.node)
        for candidate in candidates:
            model = parse_model(onnx, candidate.SerializeToString())
            for opset in model.opset_import:
                if opset.domain == "ai.onnx":
                    opset.domain = ""
            onnx.checker.check_model(model)
            outputs.append(ReferenceEvaluator(model).run(None, feeds))
    for actual in outputs[1:]:
        for expected, value in zip(outputs[0], actual, strict=True):
            np.testing.assert_array_equal(expected, value)


def test_real_qwen3_collection_and_roundtrip(tmp_path):
    require_runtimes()
    import onnx

    args = parse_args(
        [
            "--cache-dir",
            str(tmp_path),
            "--nodes",
            "8",
            "--payload-bytes",
            "64",
            "--n-measure",
            "1",
            "--n-warmup",
            "0",
        ]
    )
    snapshot = collect(args)
    assert len(snapshot["models"]) == 2
    assert next(iter(snapshot["models"].values()))["weights"] == "metadata-only"
    for backend in BACKENDS:
        rows = [row for row in snapshot["results"] if row["backend"] == backend]
        for operation in (
            "metadata-read",
            "metadata-write",
            "shape-inference",
            "serialize",
            "deserialize",
            "read-model",
            "write-model",
            "build-model",
            "graph-annotations",
            "optimize",
        ):
            matching = [row for row in rows if row["operation"] == operation]
            assert matching, (backend, operation)
            for row in matching:
                unsupported = backend == "onnx" and operation in {
                    "graph-annotations",
                    "optimize",
                }
                assert row["status"] == ("unsupported" if unsupported else "ok")
                if unsupported:
                    assert row["reason"]
                    assert "median" not in row
                else:
                    assert len(row["samples"]) == 1
                    assert row["median"] > 0
    import numpy as np

    model = build_model("onnx", 8, np.zeros(16, dtype="uint8"))
    assert read_metadata(parse_model(onnx, model.SerializeToString())) == read_metadata(
        model
    )
