"""Collect a size sweep from two native C++ executables; no Python ONNX APIs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SIZES = (4, 16, 64, 256, 640, 1024, 2000)
# Inline fixtures must stay below the 2 GiB Protobuf message limit.
MAX_MIB = 2000
COMMON = {
    "metadata-read",
    "metadata-write",
    "shape-inference",
    "build-model",
    "serialize",
    "deserialize",
}
LIGHT_ONLY = {"graph-annotations", "optimize"}
FILE_OPERATIONS = ("read-model", "write-model")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--onnx-light", type=Path, required=True)
    parser.add_argument("--onnx-version", required=True)
    parser.add_argument("--onnx-light-version", required=True)
    parser.add_argument(
        "--run-id", default=os.environ.get("GITHUB_RUN_ID"), required=False
    )
    parser.add_argument("--machine", required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv)
    if not args.run_id:
        parser.error("--run-id is required outside GitHub Actions")
    if not 1 <= args.repeats <= 100 or not 1 <= args.warmup <= 100:
        parser.error(
            "Use 1–100 measured iterations and at least one warm-up (max 100)."
        )
    if len(set(args.sizes)) != len(args.sizes) or not all(
        1 <= n <= MAX_MIB for n in args.sizes
    ):
        parser.error(f"Use unique weight sizes between 1 and {MAX_MIB} MiB.")
    return args


def cases(backend):
    graph_ops = COMMON | (LIGHT_ONLY if backend == "onnx-light" else set())
    return {(op, 0, 1) for op in graph_ops} | {
        (op, files, threads)
        for op in FILE_OPERATIONS
        for files in (1, 2)
        for threads in ((1, 4) if backend == "onnx-light" else (1,))
    }


def parse_samples(text, backend, scenario, repeats):
    expected = cases(backend)
    records = {}
    for line in text.splitlines():
        operation, files, threads, *values = line.split("\t")
        key = operation, int(files), int(threads)
        if key not in expected or key in records:
            raise ValueError(f"{backend}/{scenario}: unexpected or repeated case {key}")
        samples = [float(value) for value in values]
        if len(samples) != repeats or any(
            not math.isfinite(s) or s <= 0 for s in samples
        ):
            raise ValueError(
                f"{backend}/{scenario}/{key}: invalid sample values or count"
            )
        records[key] = {
            "samples": samples,
            "median": statistics.median(samples),
            "avg": statistics.mean(samples),
            "min": min(samples),
            "max": max(samples),
        }
    if missing := expected - records.keys():
        raise ValueError(f"{backend}/{scenario}: missing cases {sorted(missing)}")
    for operation, files, threads in sorted(cases("onnx-light")):
        data = records.get((operation, files, threads))
        yield {
            "scenario": scenario,
            "operation": operation,
            "files": files,
            "threads": threads,
            "backend": backend,
            **(
                {"status": "ok", **data}
                if data is not None
                else {
                    "status": "unsupported",
                    "reason": (
                        "ONNX reference adapter is sequential"
                        if files
                        else "No equivalent native ONNX API"
                    ),
                }
            ),
        }


def describe_fixture(directory, size):
    filenames = ("inline.onnx", "external.onnx", "external.onnx.data")
    inputs = {}
    for name in filenames:
        path = directory / name
        with path.open("rb") as stream:
            inputs[name] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }
    weights = size * 2**20
    if (
        inputs["external.onnx.data"]["bytes"] != weights
        or inputs["inline.onnx"]["bytes"] <= weights
        or not 0 < inputs["external.onnx"]["bytes"] < weights
    ):
        raise ValueError(f"Invalid inline or external fixture for {size} MiB")
    return {"weight_mib": size, "inputs": inputs}


def collect(args):
    models, results = {}, []
    backends = [
        ("onnx", args.onnx.resolve()),
        ("onnx-light", args.onnx_light.resolve()),
    ]
    failure = None
    for index, size in enumerate(sorted(args.sizes)):
        scenario = f"weights-{size}-mib"
        try:
            model, rows = collect_size(args, backends, index, size, scenario)
        except (subprocess.CalledProcessError, ValueError) as error:
            # Keep the smaller sizes: larger fixtures would fail the same way.
            failure = {"scenario": scenario, "error": str(error)}
            break
        models[scenario] = model
        results.extend(rows)
    if not models:
        raise RuntimeError(f"No benchmark size completed: {failure}")
    run = {
        "run_id": args.run_id,
        "date": datetime.now(timezone.utc).isoformat(),
        "machine": args.machine,
        "versions": {"onnx": args.onnx_version, "onnx-light": args.onnx_light_version},
        "protocol": {
            "unit": "seconds",
            "warmup": args.warmup,
            "repeats": args.repeats,
            "fixtures": "dense-matmul-branches-v1",
            "read_cache": "warm",
            "write_sync": "fsync each output file",
        },
        "models": models,
        "results": results,
    }
    if failure:
        run["failure"] = failure
    return run


def collect_size(args, backends, index, size, scenario):
    rows = []
    with tempfile.TemporaryDirectory(prefix="onnx-model-cpp-") as directory:
        subprocess.run([backends[0][1], "generate", directory, str(size)], check=True)
        model = describe_fixture(Path(directory), size)
        for backend, executable in backends if index % 2 == 0 else backends[::-1]:
            print(f"{scenario} / {backend}", flush=True)
            output = subprocess.run(
                [
                    executable,
                    "run",
                    directory,
                    str(size),
                    str(args.repeats),
                    str(args.warmup),
                ],
                stdout=subprocess.PIPE,
                text=True,
                check=True,
            )
            rows.extend(parse_samples(output.stdout, backend, scenario, args.repeats))
    return model, rows


def main():
    args = parse_args()
    path = args.cache_dir / "onnx-light" / "model_benchmark_cpp.json"
    history = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {
            "schema_version": 2,
            "runs": [],
        }
    )
    if history["schema_version"] != 2 or not isinstance(history["runs"], list):
        raise ValueError("Unsupported native model benchmark data format.")
    if any(run["run_id"] == args.run_id for run in history["runs"]):
        print(f"Already recorded {args.run_id} in {path}")
        return
    run = collect(args)
    history["runs"].append(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    if failure := run.get("failure"):
        print(
            f"::warning::Recorded completed sizes only; {failure['scenario']} "
            f"failed: {failure['error']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
