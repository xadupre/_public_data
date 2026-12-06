"""Record weekly PyPI download statistics for ONNX-related packages.

The script queries `pypistats.org <https://pypistats.org>`_ for each of the
packages listed in :data:`DEFAULT_PACKAGES` and appends one row per package
to ``<package>/downloads.csv``. The cached columns are::

    date,package,last_day,last_week,last_month

``date`` is the UTC timestamp at which the data was fetched. The other
columns are the downloads (without mirrors) of the last day, the last 7 days
and the last 30 days ending the day before ``date``. They are computed from
the daily series of the ``/overall`` endpoint rather than read from the
``/recent`` endpoint, whose totals were observed to be stale for weeks and
to jump once refreshed. Existing rows still covered by the daily series
(pypistats keeps about 180 days) are recomputed the same way.

Usage::

    python scripts/record_pypi_downloads.py [--cache-dir DIR] \
        [--package NAME ...]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request

PYPISTATS_OVERALL_URL = (
    "https://pypistats.org/api/packages/{package}/overall?mirrors=false"
)

WINDOWS: dict[str, int] = {"last_day": 1, "last_week": 7, "last_month": 30}

# pypistats keeps about 180 days of daily data. A series starting later than
# this is assumed to cover the whole package history.
RETENTION_DAYS = 175

DEFAULT_PACKAGES: tuple[str, ...] = (
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-mlx",
    "onnxruntime-migraphx",
    "onnxruntime-openvino",
    "onnxruntime-qnn",
    "onnxruntime-webgpu",
    "onnxruntime-genai",
    "onnxruntime-genai-core",
    "onnxruntime-genai-cuda",
    "foundry-local-sdk",
    "skl2onnx",
    "onnxmltools",
    "onnxscript",
    "onnx-ir",
    "mobius-onnx",
    "tf2onnx",
    "llama-cpp-python",
    "ollama",
    "megatron-core",
    "sglang",
    "gguf",
    "protobuf",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "xgboost",
    "lightgbm",
    "polars",
)

CSV_FIELDS: tuple[str, ...] = (
    "date",
    "package",
    "last_day",
    "last_week",
    "last_month",
)


def _log(message: str) -> None:
    """Print ``message`` prefixed with a UTC timestamp."""
    now = dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{now}] {message}", flush=True)


def _format_iso(value: dt.datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    else:
        value = value.astimezone(dt.timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch_daily_downloads(package: str) -> dict[dt.date, int]:
    """Return daily downloads without mirrors from pypistats ``/overall``."""
    url = PYPISTATS_OVERALL_URL.format(package=package)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "xadupre.github.io-record-pypi-downloads"},
    )
    with urllib.request.urlopen(req) as resp:  # noqa: S310 - pypistats.org
        payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data")
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected pypistats payload for {package!r}: {payload!r}")
    daily: dict[dt.date, int] = {}
    for item in data:
        if item.get("category") == "without_mirrors":
            day = dt.date.fromisoformat(item["date"])
            daily[day] = daily.get(day, 0) + int(item["downloads"])
    if not daily:
        raise RuntimeError(f"No daily downloads returned for {package!r}")
    return daily


def compute_totals(daily: dict[dt.date, int], end: dt.date) -> dict[str, int] | None:
    """Sum the downloads of each window ending on ``end`` (inclusive).

    Days missing inside the series count as zero downloads. Returns ``None``
    when ``end`` or the start of the longest window is not covered.
    """
    first, last = min(daily), max(daily)
    start = end - dt.timedelta(days=max(WINDOWS.values()) - 1)
    complete_history = first > last - dt.timedelta(days=RETENTION_DAYS)
    if end > last or end < first or (start < first and not complete_history):
        return None
    return {
        key: sum(
            daily.get(end - dt.timedelta(days=offset), 0) for offset in range(days)
        )
        for key, days in WINDOWS.items()
    }


def _row_end(date: str) -> dt.date:
    """Return the last complete day reported by a row fetched at ``date``."""
    return dt.date.fromisoformat(date[:10]) - dt.timedelta(days=1)


def build_row(
    package: str, daily: dict[dt.date, int], now: dt.datetime | None = None
) -> dict[str, str]:
    """Build the CSV row for ``package`` from its daily downloads."""
    date = _format_iso(now or dt.datetime.now(tz=dt.timezone.utc))
    totals = compute_totals(daily, min(_row_end(date), max(daily))) or {}
    return {
        "date": date,
        "package": package,
        **{key: str(totals.get(key, "")) for key in WINDOWS},
    }


def repair_rows(rows: list[dict[str, str]], daily: dict[dt.date, int]) -> int:
    """Recompute rows covered by ``daily`` in place; return how many changed."""
    changed = 0
    for row in rows:
        totals = compute_totals(daily, _row_end(row["date"]))
        if totals is None:
            continue
        values = {key: str(value) for key, value in totals.items()}
        if any(row.get(key) != value for key, value in values.items()):
            row.update(values)
            changed += 1
    return changed


def read_rows(csv_path: str) -> list[dict[str, str]]:
    """Read the cached rows of ``csv_path`` (empty if it does not exist)."""
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_rows(csv_path: str, rows: list[dict[str, str]]) -> None:
    """Write ``rows`` to ``csv_path`` with the CSV header."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def record_package(package: str, cache_dir: str) -> dict[str, str]:
    """Fetch daily downloads for ``package``, repair the cache and append a row."""
    _log(f"Fetching pypistats /overall for {package}...")
    daily = fetch_daily_downloads(package)
    csv_path = os.path.join(cache_dir, package, "downloads.csv")
    rows = read_rows(csv_path)
    changed = repair_rows(rows, daily)
    row = build_row(package, daily)
    rows.append(row)
    write_rows(csv_path, rows)
    _log(f"Repaired {changed} row(s) and appended to {csv_path}: {row}")
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package",
        action="append",
        dest="packages",
        help=(
            "PyPI package to inspect. May be passed multiple times. "
            "Defaults to the ONNX-related packages listed in the script."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Root directory of the CSV cache (default: %(default)s).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    packages = tuple(args.packages) if args.packages else DEFAULT_PACKAGES
    failures: list[str] = []
    for package in packages:
        try:
            record_package(package, args.cache_dir)
        except (urllib.error.URLError, RuntimeError, ValueError) as exc:
            _log(f"ERROR: failed to record downloads for {package}: {exc}")
            failures.append(package)
    if failures:
        _log(f"Completed with failures for: {', '.join(failures)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
