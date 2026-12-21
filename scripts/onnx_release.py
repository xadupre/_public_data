"""Resolve the published Linux assets used by the ONNX Light collectors."""

import argparse
import json
import re
import subprocess
from urllib.parse import quote


def release_asset(release: dict, pattern: str) -> str:
    assets = [
        asset for asset in release["assets"] if re.fullmatch(pattern, asset["name"])
    ]
    if len(assets) != 1:
        raise ValueError(
            f"Release {release['tag_name']}: expected one asset matching {pattern!r}, "
            f"found {len(assets)}."
        )
    return assets[0]["browser_download_url"]


def wheel_url(project: str, release: dict, machine: str = "x86_64") -> str:
    distribution = project.replace("-", "_")
    # Full wheels have no build tag between the version and the Python tag.
    return release_asset(
        release,
        rf"{distribution}-[^-]+-cp312-cp312-(?:manylinux[^-]*|linux)_{machine}\.whl",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project",
        choices=(
            "onnx-light",
            "onnx-light-cpu",
            "onnx-light-cuda",
            "onnx-light-kernel-images",
        ),
    )
    parser.add_argument(
        "--machine", default="x86_64", help="Wheel architecture (default: %(default)s)"
    )
    parser.add_argument("--tag", help="Release tag (defaults to the latest release)")
    parser.add_argument(
        "--with-sdk",
        action="store_true",
        help="Emit the release tag, wheel and C++ SDK URLs as GitHub Actions outputs",
    )
    args = parser.parse_args()
    ref = f"tags/{quote(args.tag, safe='')}" if args.tag else "latest"
    release = json.loads(
        subprocess.check_output(
            ["gh", "api", f"repos/xadupre/{args.project}/releases/{ref}"], text=True
        )
    )
    wheel = wheel_url(args.project, release, args.machine)
    if args.with_sdk:
        sdk = release_asset(
            release, re.escape(f"{args.project}-cpp-linux-x86_64.tar.gz")
        )
        print(f"tag={release['tag_name']}\nwheel={wheel}\nsdk={sdk}")
    else:
        print(wheel)


if __name__ == "__main__":
    main()
