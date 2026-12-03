from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_timing_cli_writes_and_deduplicates_history(tmp_path):
    source = tmp_path / "timings.txt"
    source.write_text(
        "load/1filex1/onnx avg=12.5 ms median=12.0 ms max=13.0 ms std=0.5 ms\n"
    )
    output = tmp_path / "onnx-light/onnx_time.csv"
    command = [
        sys.executable,
        str(ROOT / "scripts/record_onnx_time.py"),
        str(source),
        "--output",
        str(output),
        "--commit",
        "abc",
        "--run-id",
        "123",
        "--machine",
        "Test CPU",
    ]
    for _ in range(2):
        subprocess.run(command, check=True, capture_output=True, text=True)
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["commit"] == "abc"
    assert rows[0]["machine"] == "Test CPU"
    assert float(rows[0]["avg"]) == 0.0125
