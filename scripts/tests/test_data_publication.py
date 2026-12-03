from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest
import yaml

from sync_data import sync_data


ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "scripts" / "commit_data.sh"
REMOTE_URL = "https://github.com/xadupre/_public_data"


def git(*args: str | Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *map(str, args)], check=check, capture_output=True, text=True
    )


@pytest.fixture
def remote(tmp_path):
    remote = tmp_path / "remote.git"
    git("init", "--bare", "--initial-branch=main", remote)
    seed = tmp_path / "seed"
    git("clone", remote, seed)
    git("-C", seed, "config", "user.name", "Test User")
    git("-C", seed, "config", "user.email", "test@example.com")
    (seed / "onnx").mkdir()
    (seed / "onnx/stats.csv").write_text("value\n1\n")
    (seed / "onnx/coverage.json").write_text('{"value": 1}\n')
    git("-C", seed, "add", ".")
    git("-C", seed, "commit", "-m", "Initial data")
    git("-C", seed, "push", "origin", "main")
    return remote


def clone(remote: Path, path: Path) -> Path:
    git("clone", remote, path)
    git("-C", path, "remote", "set-url", "origin", REMOTE_URL)
    git("-C", path, "config", f"url.file://{remote}.insteadOf", REMOTE_URL)
    return path


def publish(repo: Path, *paths: str):
    return subprocess.run(
        ["bash", str(HELPER), str(repo), "Update data", *paths],
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_ALLOW_PROTOCOL": "file:https"},
    )


def test_staging_and_applying_preserve_paths_and_bytes(tmp_path):
    source = tmp_path / "source"
    (source / "onnx").mkdir(parents=True)
    (source / "onnx/stats.csv").write_bytes(b"value\r\n2\r\n")
    (source / "onnx/coverage.json").write_bytes(b'{"value": 2}\n')
    staged = tmp_path / "artifact"
    target = tmp_path / "target"
    patterns = ["onnx/stats.csv", "onnx/coverage.json"]
    assert sync_data(source, staged, patterns, apply=False) == 2
    assert sync_data(staged, target, patterns, apply=True) == 2
    for path in patterns:
        assert (source / path).read_bytes() == (target / path).read_bytes()


@pytest.mark.parametrize("name", ["github-stars.json", "vscode-downloads.json"])
def test_allowed_root_data_can_be_created_and_published(tmp_path, name):
    source = tmp_path / "source"
    source.mkdir()
    (source / name).write_bytes(b'{"history": []}\n')
    staged = tmp_path / "artifact"
    target = tmp_path / "target"
    assert sync_data(source, staged, [name], apply=False) == 1
    assert sync_data(staged, target, [name], apply=True) == 1
    assert (target / name).read_bytes() == (source / name).read_bytes()


def test_release_journals_are_transferred_without_deleting_other_data(tmp_path):
    source = tmp_path / "source"
    project = source / "github-release-downloads/owner/repo"
    project.mkdir(parents=True)
    (source / "github-release-downloads/index.json").write_text('{"history": []}')
    for name in ("assets.json", "2026-01-01.json", "2026-01-02.json"):
        (project / name).write_text("{}")
    staged = tmp_path / "artifact"
    target = tmp_path / "target"
    (target / "unrelated").mkdir(parents=True)
    (target / "unrelated/data.json").write_text('{"keep": true}')
    patterns = [
        "github-release-downloads/index.json",
        "github-release-downloads/*/*/*.json",
    ]
    assert sync_data(source, staged, patterns, apply=False) == 4
    assert sync_data(staged, target, patterns, apply=True) == 4
    assert (target / "unrelated/data.json").read_text() == '{"keep": true}'
    for path in source.rglob("*.json"):
        assert (target / path.relative_to(source)).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("kind", ["unexpected", "symlink", "invalid-json", "missing"])
def test_invalid_artifact_is_rejected_before_copying(tmp_path, kind):
    source = tmp_path / "artifact"
    (source / "onnx").mkdir(parents=True)
    expected = source / "onnx/coverage.json"
    expected.write_text('{"value": 2}')
    if kind == "unexpected":
        (source / "onnx/other.csv").write_text("unrequested\n")
    elif kind == "symlink":
        expected.unlink()
        expected.symlink_to(ROOT / "onnx/backend_node_coverage.json")
    elif kind == "invalid-json":
        expected.write_text("invalid json")
    else:
        expected.unlink()
    target = tmp_path / "target"
    with pytest.raises((ValueError, FileNotFoundError)):
        sync_data(source, target, ["onnx/coverage.json"], apply=True)
    assert not target.exists()


@pytest.mark.parametrize(
    "path",
    [
        "../outside.json",
        ".github/workflows/test.yml",
        "scripts/downloads.csv",
        "other.json",
        "github-stars.csv",
        "*.json",
    ],
)
def test_forbidden_output_paths_are_rejected(tmp_path, path):
    with pytest.raises(ValueError, match="Not a data path"):
        sync_data(tmp_path, tmp_path / "target", [path], apply=False)


def test_wildcard_keeps_package_directories(tmp_path):
    source = tmp_path / "source"
    for package in ("onnx", "onnx-ir"):
        (source / package).mkdir(parents=True)
        (source / package / "downloads.csv").write_text("downloads\n1\n")
    staged = tmp_path / "artifact"
    assert sync_data(source, staged, ["*/downloads.csv"], apply=False) == 2
    assert sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*.csv")) == [
        "onnx-ir/downloads.csv",
        "onnx/downloads.csv",
    ]


def test_publishing_only_commits_declared_data(remote, tmp_path):
    repo = clone(remote, tmp_path / "worker")
    (repo / "onnx/stats.csv").write_text("value\n2\n")
    (repo / "unrelated.txt").write_text("do not publish\n")
    result = publish(repo, "onnx/stats.csv")
    assert result.returncode == 0, result.stderr
    assert (
        git("--git-dir", remote, "show", "main:onnx/stats.csv").stdout == "value\n2\n"
    )
    assert (
        "unrelated.txt"
        not in git("--git-dir", remote, "ls-tree", "-r", "--name-only", "main").stdout
    )
    result = publish(repo, "onnx/stats.csv")
    assert result.returncode == 0, result.stderr
    assert "No data changes" in result.stdout


@pytest.mark.parametrize("name", ["github-stars.json", "vscode-downloads.json"])
def test_publishing_new_root_data_with_workflow_pathspec(remote, tmp_path, name):
    repo = clone(remote, tmp_path / "worker")
    (repo / name).write_text('{"history": []}\n')
    result = publish(repo, f":(glob){name}")
    assert result.returncode == 0, result.stderr
    assert (
        git("--git-dir", remote, "show", f"main:{name}").stdout == '{"history": []}\n'
    )


def test_concurrent_publications_keep_both_outputs(remote, tmp_path):
    first = clone(remote, tmp_path / "first")
    second = clone(remote, tmp_path / "second")
    (first / "onnx/stats.csv").write_text("value\n2\n")
    (second / "onnx/coverage.json").write_text('{"value": 2}\n')
    result = publish(second, "onnx/coverage.json")
    assert result.returncode == 0, result.stderr
    result = publish(first, "onnx/stats.csv")
    assert result.returncode == 0, result.stderr
    assert (
        git("--git-dir", remote, "show", "main:onnx/stats.csv").stdout == "value\n2\n"
    )
    assert (
        git("--git-dir", remote, "show", "main:onnx/coverage.json").stdout
        == '{"value": 2}\n'
    )


def test_conflicting_publications_never_overwrite_remote_data(remote, tmp_path):
    first = clone(remote, tmp_path / "first")
    second = clone(remote, tmp_path / "second")
    (first / "onnx/stats.csv").write_text("value\n2\n")
    (second / "onnx/stats.csv").write_text("value\n3\n")
    result = publish(second, "onnx/stats.csv")
    assert result.returncode == 0, result.stderr
    result = publish(first, "onnx/stats.csv")
    assert result.returncode != 0
    assert "refusing to overwrite" in result.stderr
    assert (
        git("--git-dir", remote, "show", "main:onnx/stats.csv").stdout == "value\n3\n"
    )


def test_publication_rejects_foreign_repository_and_staged_changes(remote, tmp_path):
    repo = clone(remote, tmp_path / "worker")
    git(
        "-C",
        repo,
        "remote",
        "set-url",
        "origin",
        "https://github.com/xadupre/cache_data",
    )
    result = publish(repo, "onnx/stats.csv")
    assert result.returncode != 0
    assert "unexpected repository" in result.stderr
    git("-C", repo, "remote", "set-url", "origin", REMOTE_URL)
    (repo / "unrelated.txt").write_text("do not publish\n")
    git("-C", repo, "add", "unrelated.txt")
    result = publish(repo, "onnx/stats.csv")
    assert result.returncode != 0
    assert "pre-existing staged changes" in result.stderr


@pytest.mark.parametrize(
    ("path", "pattern"),
    [
        ("github-stars.json", "github-stars.json"),
        (
            "github-release-downloads/owner/repo/2026-01-01.json",
            "github-release-downloads/*/*/*.json",
        ),
    ],
)
def test_stale_collection_is_rejected_before_applying_outputs(
    remote, tmp_path, path, pattern
):
    repo = clone(remote, tmp_path / "data")
    git("-C", repo, "config", "user.name", "Test User")
    git("-C", repo, "config", "user.email", "test@example.com")
    base = git("-C", repo, "rev-parse", "HEAD").stdout.strip()
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish_data.yml").read_text())
    step = next(
        step
        for step in workflow["jobs"]["publish"]["steps"]
        if step["name"] == "Reject data changed since collection"
    )

    def check(revision):
        return subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", step["run"]],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "BASE_REVISION": revision, "DATA_PATHS": pattern},
        )

    (repo / "onnx/stats.csv").write_text("value\n2\n")
    git("-C", repo, "add", "onnx/stats.csv")
    git("-C", repo, "commit", "-m", "Unrelated update")
    assert check(base).returncode == 0
    updated = repo / path
    updated.parent.mkdir(parents=True, exist_ok=True)
    updated.write_text('{"history": []}')
    git("-C", repo, "add", path)
    git("-C", repo, "commit", "-m", "Concurrent data update")
    result = check(base)
    assert result.returncode != 0
    assert "Data changed since collection" in result.stdout
    assert updated.read_text() == '{"history": []}'
    assert check("HEAD; touch unexpected").returncode != 0
