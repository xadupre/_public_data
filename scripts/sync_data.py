"""Transfer only the declared CSV/JSON outputs between isolated CI jobs."""

from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path, PurePosixPath
import re
import shutil

ROOT_DATA_FILES = {"github-stars.json", "vscode-downloads.json"}


def validate_path(path: PurePosixPath) -> None:
    if (
        path.is_absolute()
        or not path.parts
        or (len(path.parts) == 1 and path.name not in ROOT_DATA_FILES)
        or path.parts[0] in {"scripts", "tests"}
        or any(
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", part) for part in path.parts
        )
        or path.suffix not in {".csv", ".json"}
    ):
        raise ValueError(f"Not a data path: {path}")


def matches(path: PurePosixPath, pattern: str) -> bool:
    parts = PurePosixPath(pattern).parts
    return len(path.parts) == len(parts) and all(
        fnmatchcase(value, expected) for value, expected in zip(path.parts, parts)
    )


def sync_data(
    source: Path, destination: Path, patterns: list[str], *, apply: bool
) -> int:
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if not patterns:
        raise ValueError("At least one output path must be declared")
    for pattern in patterns:
        validate_path(PurePosixPath(pattern.replace("*", "package")))

    files = set()
    for pattern in patterns:
        found = list(source.glob(pattern))
        if not found:
            raise FileNotFoundError(f"Missing data output: {pattern}")
        files.update(found)
    if apply:
        for item in source.rglob("*"):
            if item.is_symlink() or (not item.is_dir() and item not in files):
                raise ValueError(
                    f"Unexpected artifact entry: {item.relative_to(source)}"
                )

    checked = []
    for item in sorted(files):
        relative = item.relative_to(source)
        validate_path(PurePosixPath(relative.as_posix()))
        if not any(matches(PurePosixPath(relative.as_posix()), p) for p in patterns):
            raise ValueError(f"Unexpected data output: {relative}")
        if not item.is_file() or any(
            parent.is_symlink() for parent in (item, *item.parents) if parent != source
        ):
            raise ValueError(f"Data output is not a regular file: {relative}")
        target = destination / relative
        if any(parent.is_symlink() for parent in (target, *target.parents)):
            raise ValueError(f"Symlink in destination: {relative}")
        if item.suffix == ".json":
            json.loads(item.read_text(encoding="utf-8"))
        else:
            item.read_text(encoding="utf-8")
        checked.append((item, target))

    for item, target in checked:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item, target)
    return len(checked)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "apply"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--paths", required=True, help="Newline-separated output paths")
    args = parser.parse_args()
    patterns = [line.strip() for line in args.paths.splitlines() if line.strip()]
    count = sync_data(
        args.source, args.destination, patterns, apply=args.mode == "apply"
    )
    print(f"Transferred {count} data file(s).")


if __name__ == "__main__":
    main()
