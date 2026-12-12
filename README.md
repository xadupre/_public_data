# Public data

Data recorders migrated from `xadupre/xadupre.github.io`. They now write directly
to this repository, without a checkout of `cache_data`. Existing CSV and JSON
paths and formats are preserved.

Most `record_*.yml` workflows in `.github/workflows` run weekly. The GitHub
stars, GitHub release downloads, and VS Code downloads workflows run daily,
as do the PR activity workflows for Ollama, ONNX, ONNX Runtime, ONNX Runtime
GenAI, ONNX Runtime Extensions, scikit-learn, SGLang, vLLM, and vllm.cpp. All can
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
different release tag. The package-size workflows still measure their selected
source revisions.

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
