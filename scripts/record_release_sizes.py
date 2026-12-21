"""Record wheel and shared-library sizes from the GitHub releases of a project.

Nothing is compiled. For every published release not yet recorded, the script
appends one row per Linux CPython 3.12 wheel to ``<project>/wheel_sizes.csv``
(the asset size) and one row per shared library of the primary wheel to
``<project>/so_sizes.csv`` (the uncompressed size). The primary wheel is the
x86_64 one, or the aarch64 one when no x86_64 wheel is published; aarch64
library names are suffixed with ``(aarch64)``. Only the zip central directory
is read, through HTTP range requests, so large wheels are not downloaded.

Pure Python projects (Yobx) only record their ``py3-none-any`` wheel.
Projects publishing a reduced wheel (``0reduced`` build tag) also get
``<project>/wheel_sizes_reduced.csv``. Releases published before the newest
recorded row are skipped, so an existing history is extended rather than
interleaved, except for onnx-light and Yobx whose every release is kept. The
library names of onnx-light are then suffixed with ``(release)`` to stay apart
from source builds. Rows are dated with the release publication date and the
commit is the one the release tag points to. Lines of code are counted on a shallow clone of the
newest release, even without wheels, when it is more recent than the last row of ``loc.csv``.

Usage::

    python scripts/record_release_sizes.py onnx-light-cpu [--cache-dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import record_loc

PROJECTS = (
    "onnx-light",
    "onnx-light-cpu",
    "onnx-light-cuda",
    "onnx-light-kernel-images",
    "yet-another-onnx-builder",
    "data-cube",
)
# Pure Python projects: one ``py3-none-any`` wheel, no shared library, and the
# historical ``date,commit,size,name`` layout of ``wheel_sizes.csv``.
PURE_PYTHON_PROJECTS = ("yet-another-onnx-builder",)
# Projects also publishing a reduced wheel, identified by its ``0reduced`` build tag.
REDUCED_PROJECTS = ("onnx-light",)
# Projects whose every release is recorded, including releases older than rows
# already present in the history.
ALL_RELEASE_PROJECTS = ("onnx-light", "yet-another-onnx-builder")
WHEEL_HEADER = ("date", "commit", "run_id", "size", "name")
SO_HEADER = ("date", "commit", "size", "name")
SHARED_SUFFIXES = (".so", ".dylib", ".pyd")


def gh_api(path: str) -> Any:
    return json.loads(subprocess.check_output(["gh", "api", path], text=True))


def list_releases(project: str, api: Callable[[str], Any] = gh_api) -> List[dict]:
    """Return published releases, oldest first."""
    releases = api(f"repos/xadupre/{project}/releases?per_page=100")
    releases = [r for r in releases if not r.get("draft") and r.get("published_at")]
    return sorted(releases, key=lambda r: r["published_at"])


def linux_wheels(project: str, release: dict, reduced: bool = False) -> List[dict]:
    """Return the Linux CPython 3.12 wheels of ``release`` (x86_64 first)."""
    distribution = re.escape(project.replace("-", "_"))
    if project in PURE_PYTHON_PROJECTS:
        pattern = re.compile(rf"{distribution}-[^-]+-py3-none-any\.whl")
        return [a for a in release.get("assets", []) if pattern.fullmatch(a["name"])]
    build_tag = "-0reduced" if reduced else ""
    pattern = re.compile(
        rf"{distribution}-[^-]+{build_tag}-cp312-cp312-(?:manylinux|linux)[^-]*_(x86_64|aarch64)\.whl"
    )
    wheels = []
    for asset in release.get("assets", []):
        match = pattern.fullmatch(asset["name"])
        if match:
            wheels.append((match.group(1) != "x86_64", asset["name"], asset))
    return [asset for _, _, asset in sorted(wheels)]


class HttpRangeReader(io.RawIOBase):
    """Read-only seekable view of a remote file using HTTP range requests."""

    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        self.position = base[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.size, self.position + len(buffer))
        if end <= self.position:
            return 0
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.position}-{end - 1}"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise RuntimeError(f"Range requests are not supported for {self.url}")
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def shared_library_sizes(archive: zipfile.ZipFile) -> List[Tuple[str, int]]:
    return [
        (os.path.basename(info.filename), info.file_size)
        for info in archive.infolist()
        if os.path.basename(info.filename).endswith(SHARED_SUFFIXES)
    ]


def remote_shared_library_sizes(asset: dict) -> List[Tuple[str, int]]:
    reader = io.BufferedReader(
        HttpRangeReader(asset["browser_download_url"], asset["size"]),
        buffer_size=1 << 16,
    )
    with zipfile.ZipFile(reader) as archive:
        return shared_library_sizes(archive)


def _read_rows(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _append_rows(path: str, header: Tuple[str, ...], rows: Iterable[tuple]) -> None:
    rows = list(rows)
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if not exists:
            writer.writerow(header)
        writer.writerows(rows)


def _new_wheels(
    path: str,
    releases: List[dict],
    select: Callable[[dict], List[dict]],
    all_releases: bool = False,
) -> List[Tuple[dict, List[dict]]]:
    """Return ``(release, wheels)`` for the wheels missing from ``path``.

    Unless ``all_releases`` is set, releases published before the newest row of
    ``path`` are skipped so an existing history is extended rather than
    interleaved.
    """
    previous = _read_rows(path)
    known: Set[str] = {row["name"] for row in previous}
    last_date = "" if all_releases else max((r["date"] for r in previous), default="")
    selected = []
    for release in releases:
        if release["published_at"] <= last_date:
            continue
        wheels = [w for w in select(release) if w["name"] not in known]
        if wheels:
            known.update(w["name"] for w in wheels)
            selected.append((release, wheels))
    return selected


def _wheel_rows(
    release: dict, wheels: List[dict], commit: str, run_id: str
) -> List[tuple]:
    return [
        (release["published_at"], commit, run_id, w["size"], w["name"]) for w in wheels
    ]


def record_sizes(
    project: str,
    cache_dir: str,
    releases: List[dict],
    commit_of: Callable[[str], str],
    library_sizes: Callable[
        [dict], List[Tuple[str, int]]
    ] = remote_shared_library_sizes,
    run_id: str = "release",
) -> List[dict]:
    """Append rows for unrecorded wheels and return the newly recorded releases."""
    folder = os.path.join(cache_dir, project)
    wheel_path = os.path.join(folder, "wheel_sizes.csv")
    so_path = os.path.join(folder, "so_sizes.csv")
    all_releases = project in ALL_RELEASE_PROJECTS
    pure_python = project in PURE_PYTHON_PROJECTS
    recorded = []
    for release, wheels in _new_wheels(
        wheel_path, releases, lambda r: linux_wheels(project, r), all_releases
    ):
        commit = commit_of(release["tag_name"])
        if pure_python:
            _append_rows(
                wheel_path,
                SO_HEADER,
                [
                    (release["published_at"], commit, w["size"], w["name"])
                    for w in wheels
                ],
            )
            recorded.append(release)
            print(f"Recorded {project} {release['tag_name']}: {wheels[0]['name']}")
            continue
        _append_rows(
            wheel_path, WHEEL_HEADER, _wheel_rows(release, wheels, commit, run_id)
        )
        primary = wheels[0]
        suffix = "" if "x86_64" in primary["name"] else " (aarch64)"
        if all_releases:
            # Keeps release libraries apart from the source-built history.
            suffix += " (release)"
        libraries = library_sizes(primary)
        if not libraries:
            raise RuntimeError(f"No shared library found in {primary['name']}.")
        _append_rows(
            so_path,
            SO_HEADER,
            [
                (release["published_at"], commit, size, name + suffix)
                for name, size in sorted(libraries)
            ],
        )
        recorded.append(release)
        print(
            f"Recorded {project} {release['tag_name']}: {[w['name'] for w in wheels]}"
        )
    if project in REDUCED_PROJECTS:
        reduced_path = os.path.join(folder, "wheel_sizes_reduced.csv")
        for release, wheels in _new_wheels(
            reduced_path,
            releases,
            lambda r: linux_wheels(project, r, reduced=True),
            all_releases,
        ):
            commit = commit_of(release["tag_name"])
            _append_rows(
                reduced_path, WHEEL_HEADER, _wheel_rows(release, wheels, commit, run_id)
            )
            print(
                f"Recorded reduced {project} {release['tag_name']}: {[w['name'] for w in wheels]}"
            )
    return recorded


def record_release_loc(
    project: str, cache_dir: str, release: dict, commit: str
) -> None:
    """Count lines of code of ``release`` unless ``loc.csv`` is already newer."""
    loc_path = os.path.join(cache_dir, project, "loc.csv")
    dates = [row["date"] for row in _read_rows(loc_path)]
    if dates and max(dates) >= release["published_at"]:
        return
    with tempfile.TemporaryDirectory() as directory:
        subprocess.check_call(
            [
                "git",
                "-c",
                "advice.detachedHead=false",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                release["tag_name"],
                f"https://github.com/xadupre/{project}.git",
                directory,
            ]
        )
        totals = record_loc.count_source_tree(directory)
    record_loc.append_rows(
        loc_path, totals, date_iso=release["published_at"], commit=commit
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("project", nargs="?", choices=PROJECTS, default=PROJECTS[0])
    parser.add_argument(
        "--cache-dir",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Root directory of the data files (default: %(default)s).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    def commit_of(tag: str) -> str:
        return gh_api(f"repos/xadupre/{args.project}/commits/{tag}")["sha"]

    releases = list_releases(args.project)
    recorded = record_sizes(
        args.project,
        args.cache_dir,
        releases,
        commit_of,
        run_id=os.environ.get("GITHUB_RUN_ID", "release"),
    )
    if not recorded:
        print(f"No new {args.project} release wheel to record.")
    if releases:
        # Lines of code do not need wheels, so releases without assets count too.
        latest = releases[-1]
        record_release_loc(
            args.project, args.cache_dir, latest, commit_of(latest["tag_name"])
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
