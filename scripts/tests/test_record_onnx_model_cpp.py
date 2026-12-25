import hashlib

import pytest

from record_onnx_model_cpp import (
    cases,
    collect,
    describe_fixture,
    parse_args,
    parse_samples,
)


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


def fake_benchmark(directory, backend):
    """Native benchmark stand-in which only succeeds on 1 MiB fixtures."""
    lines = "\\n".join(
        f"{op}\\t{files}\\t{threads}\\t0.002"
        for op, files, threads in sorted(cases(backend))
    )
    executable = directory / backend
    executable.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = generate ]; then\n'
        '  head -c $(($3 * 1048576)) /dev/zero > "$2/external.onnx.data"\n'
        '  { echo graph; cat "$2/external.onnx.data"; } > "$2/inline.onnx"\n'
        '  echo graph > "$2/external.onnx"\n'
        "  exit 0\n"
        "fi\n"
        '[ "$3" = 1 ] || exit 1\n'
        f'printf "{lines}\\n"\n'
    )
    executable.chmod(0o755)
    return str(executable)


def test_sweep_keeps_completed_sizes_when_a_larger_size_fails(tmp_path):
    args = parse_args(
        [
            "--onnx",
            fake_benchmark(tmp_path, "onnx"),
            "--onnx-light",
            fake_benchmark(tmp_path, "onnx-light"),
            "--onnx-version",
            "v1",
            "--onnx-light-version",
            "v2",
            "--run-id",
            "1",
            "--machine",
            "test",
            "--sizes",
            "2",
            "1",
            "--repeats",
            "1",
        ]
    )
    run = collect(args)
    assert list(run["models"]) == ["weights-1-mib"]
    assert {row["scenario"] for row in run["results"]} == {"weights-1-mib"}
    assert run["failure"]["scenario"] == "weights-2-mib"
