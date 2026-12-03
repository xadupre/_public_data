# Public data

Data recorders migrated from `xadupre/xadupre.github.io`. They now write directly
to this repository, without a checkout of `cache_data`. Existing CSV and JSON
paths and formats are preserved.

The `record_*.yml` workflows in `.github/workflows` run on their weekly schedules
and can also be started manually by the repository owner, on `main` only.

Two comparative benchmarks are included:

* `record_onnx_light_benchmark.yml`: ONNX Runtime, onnx-light and onnx-light-cpu
  on the ONNX backend tests; writes `onnx-light/benchmark.json`.
* `record_onnx_light_cpu_examples_benchmark.yml`: ONNX Runtime versus
  onnx-light-cpu on the CPU benchmark-tagged C++ tests. Each of the 12 data types
  has one weekly slot; writes `onnx-light-cpu/examples_benchmark.json`.

## Publishing

Configure the repository Actions secret **`BOT_TOKEN`** with a token belonging
to **xadupre**, restricted to this repository with **Contents: read and write**.
The owner's existing administrator bypass of branch rules is used; no other
collaborator or ruleset bypass needs to be added.

Build jobs have read-only GitHub permissions, do not persist checkout
credentials and never receive `BOT_TOKEN`. They upload only their declared data
outputs. A separate, reusable publication job checks out trusted scripts from
`main`, validates those outputs, verifies the token owner's identity, and
commits only the declared paths. Missing credentials or conflicting updates
fail explicitly rather than bypassing protection or overwriting newer data.

After pushing these workflows to `main`, ensure they are enabled in Actions.
The workflows in `xadupre.github.io` are not modified by this migration.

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
