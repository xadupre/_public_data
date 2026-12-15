import hashlib

import pytest

from record_onnx_model_cpp import cases, describe_fixture, parse_samples


def samples(backend, *, omit=None):
    return "\n".join(
        f"{operation}\t{files}\t{threads}\t0.002\t0.004"
        for operation, files, threads in sorted(cases(backend) - {omit})
    )


def test_native_matrix_never_invents_onnx_parallel_timings():
    rows = {
        (row["operation"], row["files"], row["threads"]): row
        for row in parse_samples(samples("onnx"), "onnx", "weights-4-mib", 2)
    }
    for op in ("read-model", "write-model"):
        for files in (1, 2):
            assert rows[op, files, 1]["median"] == 0.003
            assert rows[op, files, 4]["status"] == "unsupported"
            assert "samples" not in rows[op, files, 4]
    assert rows["optimize", 0, 1]["status"] == "unsupported"
    light = list(parse_samples(samples("onnx-light"), "onnx-light", "weights-4-mib", 2))
    assert len(light) == len(rows) and all(row["status"] == "ok" for row in light)


def test_native_output_must_be_complete_and_have_finite_samples():
    partial = samples("onnx-light", omit=("write-model", 2, 4))
    with pytest.raises(ValueError, match="missing cases"):
        list(parse_samples(partial, "onnx-light", "weights-4-mib", 2))
    invalid = samples("onnx-light").replace("0.004", "nan", 1)
    with pytest.raises(ValueError, match="invalid sample"):
        list(parse_samples(invalid, "onnx-light", "weights-4-mib", 2))


def test_fixture_must_include_the_requested_real_weights(tmp_path):
    data = b"\x01" * (2**20)
    weights = tmp_path / "external.onnx.data"
    weights.write_bytes(data)
    (tmp_path / "inline.onnx").write_bytes(b"graph" + data)
    (tmp_path / "external.onnx").write_bytes(b"graph")
    fixture = describe_fixture(tmp_path, 1)
    assert fixture["inputs"][weights.name]["sha256"] == hashlib.sha256(data).hexdigest()
    weights.write_bytes(b"")
    with pytest.raises(ValueError, match="Invalid inline or external fixture"):
        describe_fixture(tmp_path, 1)
