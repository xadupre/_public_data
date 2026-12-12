from __future__ import annotations

import csv
import datetime as dt
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import urllib.error
from urllib.parse import parse_qs, urlsplit

import pytest

import record_github_release_downloads as releases
import record_github_stars as stars
import record_pr_activity as pr_activity
import record_vscode_downloads as vscode


@pytest.fixture
def api():
    state = {
        "downloads": 10,
        "stars": 12,
        "installs": 30,
        "requests": [],
        "errors": {},
        "repositories": [
            {
                "full_name": "xadupre/onnx-light-dynamic",
                "name": "onnx-light-dynamic",
                "private": False,
            }
        ],
    }

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, payload):
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlsplit(self.path)
            state["requests"].append(self.path)
            if url.path in state["errors"]:
                self.send_error(state["errors"][url.path])
                return
            if url.path == "/users/xadupre/repos":
                self.send_json(state["repositories"])
            elif url.path.endswith("/releases"):
                self.send_json(
                    [
                        {
                            "id": 1,
                            "tag_name": "v1",
                            "draft": False,
                            "prerelease": False,
                            "published_at": "2020-01-01T00:00:00Z",
                            "assets": [
                                {
                                    "id": 42,
                                    "name": "wheel.whl",
                                    "state": "uploaded",
                                    "download_count": state["downloads"],
                                }
                            ],
                        }
                    ]
                )
            elif url.path.endswith("/pulls"):
                pulls = (
                    [
                        {
                            "number": 42,
                            "title": "Fix",
                            "user": {"login": "contributor"},
                            "created_at": "2020-01-01T00:00:00Z",
                        }
                    ]
                    if parse_qs(url.query)["state"] == ["open"]
                    else []
                )
                self.send_json(pulls)
            elif url.path.startswith("/repos/"):
                self.send_json({"stargazers_count": state["stars"]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/marketplace":
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(request)
            self.send_json(
                {
                    "results": [
                        {
                            "extensions": [
                                {
                                    "publisher": {"publisherName": "publisher"},
                                    "extensionName": "example",
                                    "statistics": [
                                        {
                                            "statisticName": "install",
                                            "value": state["installs"],
                                        }
                                    ],
                                }
                            ]
                        }
                    ]
                }
            )

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    originals = releases.API, stars.API, pr_activity.GITHUB_API, vscode.API
    releases.API = stars.API = pr_activity.GITHUB_API = base
    vscode.API = base + "/marketplace"
    try:
        yield state
    finally:
        releases.API, stars.API, pr_activity.GITHUB_API, vscode.API = originals
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("linked", [False, True])
def test_release_discovery_updates_selected_projects(api, tmp_path, linked):
    added = {"code-review-sankey", "repro-data-viewer"}
    excluded = {
        "devdash-agents",
        "yet-another-onnxruntime-extensions",
        "onnx-light-com-microsoft",
        "code-review-sankey-extra",
        "repro-data-viewer-extra",
    }
    for name in sorted(added | excluded):
        api["repositories"].append(
            {"full_name": f"xadupre/{name}", "name": name, "private": False}
        )
    home = tmp_path / "index.html"
    home.write_text(
        "".join(
            f'<a href="https://github.com/xadupre/{name}">project</a>'
            for name in sorted(added | excluded)
        )
        if linked
        else ""
    )
    selected = releases.discover_repositories("", home)
    assert {f"xadupre/{name}" for name in added} <= set(selected)
    assert not {f"xadupre/{name}" for name in excluded} & set(selected)
    assert "xadupre/onnx-light-dynamic" in selected
    assert "onnx/onnx" in selected
    for name in added:
        assert releases.is_owner_project(name)


def test_site_discovery_and_star_history(api, tmp_path):
    home = tmp_path / "index.html"
    home.write_text('<a href="https://github.com/other/onnx-extra">project</a>')
    prior = {"date": "2020-01-01", "stars": {"other/onnx-extra": 2}}
    (tmp_path / "github-stars.json").write_text(json.dumps({"history": [prior]}))
    data = stars.record_stars(
        str(tmp_path), home=home, now=dt.datetime(2020, 1, 2, tzinfo=dt.UTC)
    )
    assert data["history"][0] == prior
    assert data["history"][1]["stars"]["other/onnx-extra"] == 12
    assert data["history"][1]["stars"]["xadupre/onnx-light-dynamic"] == 12
    assert json.loads((tmp_path / "github-stars.json").read_text()) == data
    with pytest.raises(ValueError, match="--home"):
        stars.record_stars(str(tmp_path))
    with pytest.raises(ValueError, match="--home"):
        releases.record_downloads(str(tmp_path))


@pytest.mark.parametrize("recorder", [stars, releases])
def test_unavailable_repository_is_skipped(api, tmp_path, capsys, recorder):
    kwargs = {"now": dt.datetime(2020, 1, 1, tzinfo=dt.UTC)}
    recorder_func = (
        recorder.record_stars if recorder is stars else recorder.record_downloads
    )
    recorder_func(str(tmp_path), repositories=["owner/missing"], **kwargs)
    endpoint = "/repos/owner/missing"
    if recorder is releases:
        endpoint += "/releases"
    api["errors"][endpoint] = 404

    data = recorder_func(
        str(tmp_path),
        repositories=["owner/missing", "owner/available"],
        now=dt.datetime(2020, 1, 2, tzinfo=dt.UTC),
    )
    assert "owner/missing" in capsys.readouterr().err
    if recorder is stars:
        assert data["history"][0]["stars"] == {"owner/missing": 12}
        assert data["history"][1]["stars"] == {"owner/available": 12}
    else:
        assert data["history"][0]["totals"] == {"owner/missing": 10}
        assert data["history"][1]["totals"] == {"owner/available": 10}
        missing = next(
            item
            for item in data["repositories"]
            if item["repository"] == "owner/missing"
        )
        assert missing["unavailable"] is True
        assert missing["total"] == 10
        assert missing["dates"] == ["2020-01-01"]
        assert (
            tmp_path / "github-release-downloads/owner/missing/2020-01-01.json"
        ).exists()


@pytest.mark.parametrize("recorder", [stars, releases])
def test_repository_errors_do_not_publish_empty_or_partial_data(
    api, tmp_path, recorder
):
    recorder_func = (
        recorder.record_stars if recorder is stars else recorder.record_downloads
    )
    output = (
        tmp_path / "github-stars.json"
        if recorder is stars
        else tmp_path / "github-release-downloads/index.json"
    )
    recorder_func(str(tmp_path), repositories=["owner/available"])
    before = output.read_bytes()
    endpoint = "/repos/owner/missing"
    if recorder is releases:
        endpoint += "/releases"
    api["errors"][endpoint] = 404
    with pytest.raises(RuntimeError, match="No accessible repositories"):
        recorder_func(str(tmp_path), repositories=["owner/missing"])
    assert output.read_bytes() == before

    api["errors"][endpoint] = 403
    with pytest.raises(urllib.error.HTTPError, match="403"):
        recorder_func(str(tmp_path), repositories=["owner/available", "owner/missing"])
    assert output.read_bytes() == before


@pytest.mark.parametrize(
    ("recorder", "output"),
    [
        (stars, "github-stars.json"),
        (releases, "github-release-downloads/index.json"),
    ],
)
def test_cli_discovers_projects_from_website_checkout(api, tmp_path, recorder, output):
    home = tmp_path / "index.html"
    home.write_text('<a href="https://github.com/other/onnx-extra">project</a>')
    assert recorder.main(["--cache-dir", str(tmp_path), "--home", str(home)]) == 0
    data = json.loads((tmp_path / output).read_text())
    if recorder is stars:
        assert "other/onnx-extra" in data["history"][-1]["stars"]
        assert data["history"][-1]["stars"]["localai-org/vllm.cpp"] == api["stars"]
    else:
        assert {"other/onnx-extra", "localai-org/vllm.cpp"} <= {
            item["repository"] for item in data["repositories"]
        }


def release_index(directory: Path, *, include_total=True):
    repository = "owner/repo"
    dates = ["2020-01-01", "2020-01-02"]
    directory.mkdir()
    data = {
        "format": "daily-delta-v1",
        "repositories": [
            {
                "repository": repository,
                "directory": repository,
                "total": 5,
                "dates": dates,
            }
        ],
        "history": [
            {"date": dates[0], "totals": {repository: 3} if include_total else {}},
            {"date": dates[1], "totals": {repository: 5}},
        ],
    }
    (directory / "index.json").write_text(json.dumps(data))
    return data


def test_unavailable_release_history_can_be_restored(api, tmp_path):
    directory = tmp_path / "github-release-downloads"
    previous = release_index(directory)
    endpoint = "/repos/owner/repo/releases"
    api["errors"][endpoint] = 404
    result = releases.record_downloads(
        str(tmp_path),
        repositories=["owner/available", "owner/repo"],
        now=dt.datetime(2020, 1, 3, tzinfo=dt.UTC),
    )
    missing = next(
        item for item in result["repositories"] if item["repository"] == "owner/repo"
    )
    assert missing == {**previous["repositories"][0], "unavailable": True}
    assert result["history"][:2] == previous["history"]

    del api["errors"][endpoint]
    restored = releases.record_downloads(
        str(tmp_path),
        repositories=["owner/repo"],
        now=dt.datetime(2020, 1, 4, tzinfo=dt.UTC),
    )
    item = restored["repositories"][0]
    assert "unavailable" not in item
    assert item["dates"] == ["2020-01-01", "2020-01-02", "2020-01-04"]
    row = json.loads((directory / "owner/repo/2020-01-01.json").read_text())
    assert row["observed"] is False
    assert row["total"] == 3


@pytest.mark.parametrize("temporary_directory", [False, True])
def test_missing_release_journals_preserve_totals_without_inventing_assets(
    api, tmp_path, capsys, temporary_directory
):
    directory = tmp_path / "github-release-downloads"
    previous = release_index(directory)
    if temporary_directory:
        project = directory / "owner/repo"
        project.mkdir(parents=True)
        (project / "assets.json.tmp").write_text("{}")
    result = releases.record_downloads(
        str(tmp_path),
        repositories=["owner/repo"],
        now=dt.datetime(2020, 1, 3, tzinfo=dt.UTC),
    )
    assert "Per-asset history is unavailable" in capsys.readouterr().out
    assert result["history"][:2] == previous["history"]
    project = directory / "owner/repo"
    for day, total in (("2020-01-01", 3), ("2020-01-02", 5)):
        row = json.loads((project / f"{day}.json").read_text())
        assert row["total"] == total
        assert row["observed"] is False
        assert row["assets"] == row["releases"] == {}
    current = json.loads((project / "2020-01-03.json").read_text())
    assert current["observed"] is True
    assert current["assets"]["42"]["downloads"] == 10
    assert json.loads((project / "assets.json").read_text()) == {"42": "wheel.whl"}

    old_journal = (project / "2020-01-01.json").read_bytes()
    api["downloads"] = 12
    releases.record_downloads(
        str(tmp_path),
        repositories=["owner/repo"],
        now=dt.datetime(2020, 1, 4, tzinfo=dt.UTC),
    )
    assert (project / "2020-01-01.json").read_bytes() == old_journal
    assert (
        json.loads((project / "2020-01-04.json").read_text())["assets"]["42"][
            "downloads"
        ]
        == 2
    )


@pytest.mark.parametrize("problem", ["partial-history", "missing-index-total"])
def test_incomplete_release_history_fails_without_replacing_index(
    api, tmp_path, problem
):
    directory = tmp_path / "github-release-downloads"
    release_index(directory, include_total=problem != "missing-index-total")
    if problem == "partial-history":
        project = directory / "owner/repo"
        project.mkdir(parents=True)
        (project / "assets.json").write_text("{}")
    before = (directory / "index.json").read_bytes()
    with pytest.raises(FileNotFoundError):
        releases.record_downloads(
            str(tmp_path),
            repositories=["owner/repo"],
            now=dt.datetime(2020, 1, 3, tzinfo=dt.UTC),
        )
    assert (directory / "index.json").read_bytes() == before


def test_pr_collector_preserves_previous_rows_and_writes_open_pulls(api, tmp_path):
    path = tmp_path / "repo/pr_activity.csv"
    previous = dict.fromkeys(pr_activity.CSV_FIELDS, "0")
    previous["date"] = "2020-01-01T00:00:00Z"
    previous["open_prs"] = "9"
    pr_activity.write_snapshot(str(path), previous)
    assert pr_activity.main(["--cache-dir", str(tmp_path), "--repo", "owner/repo"]) == 0
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0] == previous
    assert rows[-1]["open_prs"] == "1"
    pulls = json.loads((path.parent / "open_pulls.json").read_text())
    assert pulls["latest"][0]["number"] == 42
    assert pulls["oldest"][0]["number"] == 42


def test_unavailable_pr_repository_keeps_previous_data(api, tmp_path, capsys):
    directory = tmp_path / "repo"
    directory.mkdir()
    csv_path = directory / "pr_activity.csv"
    json_path = directory / "open_pulls.json"
    csv_path.write_text("existing,csv\n")
    json_path.write_text('{"existing": true}\n')
    previous_csv = csv_path.read_bytes()
    previous_json = json_path.read_bytes()
    api["errors"]["/repos/owner/repo/pulls"] = 404

    assert pr_activity.main(["--cache-dir", str(tmp_path), "--repo", "owner/repo"]) == 0
    assert "owner/repo" in capsys.readouterr().err
    assert csv_path.read_bytes() == previous_csv
    assert json_path.read_bytes() == previous_json


def test_other_pr_api_errors_still_fail_without_replacing_data(api, tmp_path):
    directory = tmp_path / "repo"
    directory.mkdir()
    csv_path = directory / "pr_activity.csv"
    json_path = directory / "open_pulls.json"
    csv_path.write_text("existing,csv\n")
    json_path.write_text('{"existing": true}\n')
    previous_csv = csv_path.read_bytes()
    previous_json = json_path.read_bytes()
    api["errors"]["/repos/owner/repo/pulls"] = 403

    with pytest.raises(urllib.error.HTTPError, match="403"):
        pr_activity.main(["--cache-dir", str(tmp_path), "--repo", "owner/repo"])
    assert csv_path.read_bytes() == previous_csv
    assert json_path.read_bytes() == previous_json


def test_vscode_collector_uses_site_configuration_and_keeps_history(api, tmp_path):
    config = tmp_path / "extensions.json"
    config.write_text(
        json.dumps(
            [{"id": "publisher.example", "name": "Example", "category": "Tools"}]
        )
    )
    path = tmp_path / "vscode-downloads.json"
    previous = {"date": "2020-01-01", "installs": {"publisher.example": 20}}
    path.write_text(json.dumps({"history": [previous]}))
    args = ["--cache-dir", str(tmp_path), "--extensions", str(config)]
    assert vscode.main(args) == 0
    api["installs"] = 31
    assert vscode.main(args) == 0
    data = json.loads(path.read_text())
    assert len(data["history"]) == 2
    assert data["history"][0] == previous
    assert data["history"][1]["installs"] == {"publisher.example": 31}
    assert api["requests"][0]["flags"] == 256
