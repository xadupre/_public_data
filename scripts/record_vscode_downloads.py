"""Record daily Marketplace install counts for the tracked VS Code extensions.

The install statistic matches the public Marketplace counter and the source
extension list. It does not measure unique users or backend usage. Period
changes are computed by the browser from exact 1/7/30-day baselines; the
Marketplace does not provide historical daily counts.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://marketplace.visualstudio.com/_apis/public/gallery/extensionquery"


def load_extensions(path: Path) -> list[dict[str, str]]:
    extensions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(extensions, list) or not extensions:
        raise ValueError("No VS Code extensions selected")
    seen = set()
    for extension in extensions:
        identifier = extension["id"].lower()
        if not re.fullmatch(r"[a-z0-9-]+\.[a-z0-9_-]+", identifier):
            raise ValueError(f"Invalid extension ID: {identifier!r}")
        if identifier in seen:
            raise ValueError(f"Duplicate extension ID: {identifier}")
        seen.add(identifier)
        if not extension.get("name") or not extension.get("category"):
            raise ValueError(f"Missing extension metadata: {identifier}")
    return extensions


def fetch_installs(extensions: list[dict[str, str]]) -> dict[str, int | None]:
    """Fetch and validate all counters before permitting any cache changes."""
    identifiers = {extension["id"].lower(): extension["id"] for extension in extensions}
    request = urllib.request.Request(
        API,
        data=json.dumps(
            {
                "filters": [
                    {
                        "criteria": [
                            {"filterType": 7, "value": identifier}
                            for identifier in identifiers
                        ],
                        "pageNumber": 1,
                        "pageSize": len(identifiers),
                    }
                ],
                "flags": 256,  # IncludeStatistics
            }
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json;api-version=7.1-preview.1",
            "User-Agent": "xadupre.github.io-record-vscode-downloads",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = json.load(response)
    counts = {}
    for result in payload["results"]:
        for extension in result["extensions"]:
            identifier = (
                extension["publisher"]["publisherName"]
                + "."
                + extension["extensionName"]
            ).lower()
            if identifier not in identifiers:
                raise ValueError(
                    f"Unexpected extension in Marketplace response: {identifier}"
                )
            if identifiers[identifier] in counts:
                raise ValueError(f"Duplicate Marketplace result: {identifier}")
            statistic = next(
                (
                    item
                    for item in extension.get("statistics", [])
                    if item["statisticName"] == "install"
                ),
                None,
            )
            if statistic is None:
                print(
                    f"WARNING: Marketplace has not published an install count for "
                    f"{identifier}; recording an unknown observation.",
                    flush=True,
                )
                counts[identifiers[identifier]] = None
                continue
            count = statistic["value"]
            if (
                type(count) not in (int, float)
                or not math.isfinite(count)
                or count < 0
                or int(count) != count
            ):
                raise ValueError(f"Invalid install count for {identifier}: {count!r}")
            counts[identifiers[identifier]] = int(count)
    missing = set(identifiers.values()) - counts.keys()
    if missing:
        raise ValueError(
            f"Missing Marketplace extensions: {', '.join(sorted(missing))}"
        )
    return counts


def record_downloads(
    cache_dir: str,
    extensions_path: Path,
    now: dt.datetime | None = None,
) -> dict:
    """Replace same-day snapshots and preserve all previous observation days."""
    extensions = load_extensions(extensions_path)
    counts = fetch_installs(extensions)
    path = Path(cache_dir) / "vscode-downloads.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    history = {row["date"]: row for row in previous.get("history", [])}
    timestamp = now or dt.datetime.now(dt.UTC)
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=dt.UTC)
    timestamp = timestamp.astimezone(dt.UTC)
    day = timestamp.strftime("%Y-%m-%d")
    history[day] = {"date": day, "installs": counts}
    data = {
        "updated_at": timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extensions": extensions,
        "history": [history[key] for key in sorted(history)],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"Recorded installs for {len(counts)} extensions in {path}", flush=True)
    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=str(ROOT))
    parser.add_argument(
        "--extensions", type=Path, required=True, help="Website extension list."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    record_downloads(args.cache_dir, args.extensions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
