# Public data

Data recorders migrated from `xadupre/xadupre.github.io`. They now write directly
to this repository, without a checkout of `cache_data`. Existing CSV and JSON
paths and formats are preserved.

Most `record_*.yml` workflows in `.github/workflows` run weekly. The GitHub
stars, GitHub release downloads, and VS Code downloads workflows run daily,
as do the PR activity workflows for data-cube, Ollama, ONNX, ONNX Runtime, ONNX Runtime
GenAI, ONNX Runtime Extensions, llama.cpp, scikit-learn, SGLang, vLLM, and vllm.cpp. All can
also be started manually by the repository owner, on `main` only.

The stars and release-download collectors check out `xadupre.github.io` read-only
to discover repositories from `index.html`; the VS Code collector reads the
website's `assets/vscode-extensions.json` as its single extension list. For local
collection, pass `--home PATH` for discovery or `--extensions PATH` for VS Code.
They write `github-stars.json`, `vscode-downloads.json`, and
`github-release-downloads/` at this repository's root. The first two files will
be created on their first successful runs if no earlier history is available.
The stars, release-download, and PR-activity collectors warn and skip
repositories returning HTTP 404, preserving earlier history. The release index
marks its last known entry as unavailable. Other API errors still fail.

Some projects in the existing release-download index have no corresponding
per-project journals in this repository. On collection, their existing index
totals are preserved as unobserved historical entries, with a warning; missing
per-asset historical counts cannot be reconstructed. A partially present project
history remains an error.

The onnx-light coverage and backend benchmark workflows install full wheels
from the latest GitHub releases. The load/save timings workflow uses the wheel,
C++ SDK and timing sources from the same release; a manual run can select a
different release tag. The package-size workflows read the wheels attached to
the GitHub releases and compile nothing.

Two comparative benchmarks are included:

* `record_onnx_light_benchmark.yml`: ONNX Runtime, onnx-light and onnx-light-cpu
  on the ONNX backend tests; writes `onnx-light/benchmark.json`. It also records
  shape inference, inplace, release-after and shape-tag coverage using the same
  releases. It runs on Mondays at 07:41 UTC; successful collections can still be
  published if another collection fails, and the run reports the failure.
* `record_onnx_light_cpu_examples_benchmark.yml`: ONNX Runtime versus
  onnx-light-cpu on the CPU benchmark-tagged C++ tests. It installs the full
  wheels from the latest GitHub releases of onnx-light and onnx-light-cpu.
  Each of the 12 data types has one weekly slot; writes
  `onnx-light-cpu/examples_benchmark.json`.

## onnx-light extensions

`record_size_onnx_light.yml`, `record_size_onnx_light_cpu.yml`,
`record_size_onnx_light_cuda.yml`, `record_size_onnx_light_kernel_images.yml`,
`record_size_yobx.yml` and `record_size_data_cube.yml` run on Mondays without compiling anything. `scripts/record_release_sizes.py` appends the size of the Linux
CPython 3.12 wheels of each release newer than the last recorded row (every
release for onnx-light and Yobx, including older ones), and the
uncompressed size of the shared libraries of the x86_64 wheel (or the aarch64
one when no x86_64 wheel is published). Yobx only has a pure Python wheel, so
its workflow records the wheel size and lines of code. It reads only the zip central directory
through HTTP range requests. Lines of code are counted on the newest release tag.
The onnx-light reduced wheels (`0reduced` build tag) go to
`onnx-light/wheel_sizes_reduced.csv`; the onnx-light workflow also computes the
schema comparison with the latest release wheel and `onnx-weekly`. The
onnx-light and onnx-light-cpu histories recorded before this change come from
source builds.

The kernel-images workflow also installs the latest manylinux x86_64 release
and the onnx-light release it pins, then records the `ImageDecoder` backend
tests with the image kernels registered in
`onnx-light-kernel-images/backend_test_coverage.json`. This step is skipped
while no such wheel is published.

GitHub-hosted runners have no GPU, so `onnx-light-cuda/backend_test_coverage.json`
is collected on a machine with a CUDA device and committed manually. With
onnx-light and onnx-light-cuda importable, run:

```bash
python scripts/record_extension_backend_coverage.py onnx-light-cuda
```

Every backend test runs on `GPU0` in a child process; it passes when its outputs
match and at least one onnx-light-cuda kernel ran.

## Native C++ model benchmarks

`record_onnx_model_benchmark.yml` runs Mondays at 08:43 UTC and appends
`onnx-light/model_benchmark_cpp.json`. It builds two standalone C++ programs,
using the released onnx-light SDK and a pinned ONNX reference. A manual run can
choose an onnx-light release tag (`ref`) supported by the native benchmark APIs.
The history and size-scaling dashboards read these same snapshots. The previous
Python-only model manipulation data remains in `onnx-light/model_benchmark.json`
and is not mixed with the new results.

Each run uses one graph topology and sweeps 4, 16, 64, 256 and 640 MiB of
materialized weights. Both libraries load the same one-file and two-file
fixtures. Load times include reading weights from a warmed OS cache, without
zero-copy. Save times include `fsync` on each freshly created output file.
onnx-light runs each file mode with 1 and 4 requested threads; the ONNX reference
uses Protobuf C++ and a sequential adapter for external tensor data. The ONNX
four-thread cells are unsupported, not copied from the single-thread results.

The in-memory tests cover metadata, shape inference (from a graph without
computed shapes), native GraphBuilder vs ONNX ModelProto construction, and
serialization/parsing. Annotations and optimization are onnx-light only. The
annotation operation includes shape computation; optimization includes model
import and export. Fixture generation, preparation and validation are outside
the timed operations. Samples, version labels, input hashes and the measurement
protocol are saved. A failed operation or incomplete matrix prevents publication.

To collect locally, configure `benchmarks/model_cpp` twice with
`MODEL_BENCHMARK_BACKEND=onnx` and `MODEL_BENCHMARK_BACKEND=onnx-light` (the latter
requires the released SDK in `CMAKE_PREFIX_PATH`). Build `model_benchmark` in
each build directory, then pass both binaries and their versions to
`python scripts/record_onnx_model_cpp.py`; `--sizes 4` selects a small smoke run.

## Publishing

Configure the repository Actions secret **`BOT_TOKEN`** with a token belonging
to **xadupre**, restricted to this repository with **Contents: read and write**.
The owner's existing administrator bypass of branch rules is used; no other
collaborator or ruleset bypass needs to be added.

Build jobs have read-only GitHub permissions, do not persist checkout
credentials and never receive `BOT_TOKEN`. They upload only their declared data
outputs. A separate, reusable publication job checks out trusted scripts from
`main`, validates those outputs, verifies the token owner's identity, and
commits only the declared paths. The daily collectors and the combined
onnx-light workflow also reject publication if their declared outputs changed
since collection began. Missing credentials or conflicting updates fail explicitly.

After pushing these workflows to `main`, ensure they are enabled in Actions.

## Local checks

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check scripts
python -m ruff format --check scripts
python -m pytest
```

Recorder scripts keep `--cache-dir` as an override; its default is now this
checkout's root, irrespective of the current working directory. Running the
ONNX recorders requires their corresponding compiled runtime dependencies.
