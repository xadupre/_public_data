"""Record daily snapshots of pull request activity for GitHub repositories.

The snapshot contains the current number of open pull requests; the numbers
opened, closed, and merged during the preceding day and seven days; and the
average age in days of open PRs and PRs merged during the preceding 365 days.
The merged-age window advances daily, excluding expired merges and including new ones.
Merged PR age is measured from creation to merge; its average is blank when
no valid ages are available. Rows are stored in ``<repo>/pr_activity.csv``.

Usage::

    python scripts/record_pr_activity.py [--cache-dir DIR]
        [--repo owner/name [--repo owner/name ...]]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import urllib.error
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

from github_api import (
    GITHUB_API,
    _format_iso,
    _log,
    _parse_iso,
    _request,
    warn_if_repository_unavailable,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "microsoft/onnxruntime"
CSV_FIELDS = (
    "date",
    "open_prs",
    "opened_prs_7d",
    "closed_prs_7d",
    "merged_prs_7d",
    "opened_prs_1d",
    "closed_prs_1d",
    "merged_prs_1d",
    "avg_open_age_days",
    "avg_merged_age_days_365d",
)


def iter_pulls(repo: str, state: str, token: str | None) -> Iterator[dict]:
    """Yield pull requests in descending update order."""
    page = 1
    per_page = 100
    while True:
        params = {
            "state": state,
            "sort": "updated",
            "direction": "desc",
            "per_page": str(per_page),
            "page": str(page),
        }
        url = f"{GITHUB_API}/repos/{repo}/pulls?" + urllib.parse.urlencode(params)
        payload, _ = _request(url, token)
        if not isinstance(payload, list) or not payload:
            return
        yield from payload
        if len(payload) < per_page:
            return
        page += 1


def _is_at_or_after(value: str | None, since: dt.datetime) -> bool:
    """Return whether an ISO timestamp is on or after ``since``."""
    if not value:
        return False
    try:
        return _parse_iso(value) >= since
    except ValueError:
        return False


def collect_snapshot(
    repo: str,
    token: str | None,
    now: dt.datetime | None = None,
    open_pulls: list[dict] | None = None,
) -> dict[str, str]:
    """Collect the current PR activity metrics for ``repo``."""
    if now is None:
        now = dt.datetime.now(tz=dt.timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    else:
        now = now.astimezone(dt.timezone.utc)

    if open_pulls is None:
        open_pulls = list(iter_pulls(repo, "open", token))
    ages = []
    for pr in open_pulls:
        created_at = pr.get("created_at")
        if not created_at:
            continue
        try:
            created = _parse_iso(created_at)
        except ValueError:
            continue
        ages.append(max(0.0, (now - created).total_seconds() / 86400))

    since = now - dt.timedelta(days=7)
    since_day = now - dt.timedelta(days=1)
    since_year = now - dt.timedelta(days=365)
    opened = 0
    closed = 0
    merged = 0
    opened_day = 0
    closed_day = 0
    merged_day = 0
    merged_ages = []
    for pr in open_pulls:
        if _is_at_or_after(pr.get("created_at"), since):
            opened += 1
        if _is_at_or_after(pr.get("created_at"), since_day):
            opened_day += 1
    for pr in iter_pulls(repo, "closed", token):
        updated_at = pr.get("updated_at")
        if updated_at:
            try:
                if _parse_iso(updated_at) < since_year:
                    break
            except ValueError:
                pass
        if _is_at_or_after(pr.get("created_at"), since):
            opened += 1
        if _is_at_or_after(pr.get("created_at"), since_day):
            opened_day += 1
        if _is_at_or_after(pr.get("closed_at"), since):
            closed += 1
        if _is_at_or_after(pr.get("closed_at"), since_day):
            closed_day += 1
        if _is_at_or_after(pr.get("merged_at"), since):
            merged += 1
        if _is_at_or_after(pr.get("merged_at"), since_year):
            if pr.get("created_at"):
                try:
                    merged_at = _parse_iso(pr["merged_at"])
                    age = (
                        merged_at - _parse_iso(pr["created_at"])
                    ).total_seconds() / 86400
                except ValueError:
                    pass
                else:
                    if age >= 0 and merged_at <= now:
                        merged_ages.append(age)
        if _is_at_or_after(pr.get("merged_at"), since_day):
            merged_day += 1

    average_age = sum(ages) / len(ages) if ages else 0.0
    return {
        "date": _format_iso(now),
        "open_prs": str(len(open_pulls)),
        "opened_prs_7d": str(opened),
        "closed_prs_7d": str(closed),
        "merged_prs_7d": str(merged),
        "opened_prs_1d": str(opened_day),
        "closed_prs_1d": str(closed_day),
        "merged_prs_1d": str(merged_day),
        "avg_open_age_days": f"{average_age:.2f}",
        "avg_merged_age_days_365d": (
            f"{sum(merged_ages) / len(merged_ages):.2f}" if merged_ages else ""
        ),
    }


def write_snapshot(csv_path: str, snapshot: dict[str, str]) -> None:
    """Insert or replace the snapshot for its UTC calendar date."""
    rows: list[dict[str, str]] = []
    snapshot_day = snapshot["date"][:10]
    if os.path.exists(csv_path):
        with open(csv_path, newline="", encoding="utf-8") as stream:
            rows = [
                row
                for row in csv.DictReader(stream)
                if (row.get("date") or "")[:10] != snapshot_day
            ]
    rows.append(snapshot)
    for row in rows:
        # Historical seven-day averages cannot stand in for yearly averages.
        row.pop("avg_merged_age_days_7d", None)
    rows.sort(key=lambda row: row["date"])
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_open_pull_tables(
    json_path: str, pulls: list[dict], now: dt.datetime | None = None
) -> None:
    """Write the newest and oldest currently open pull requests and their ages."""
    if now is None:
        now = dt.datetime.now(tz=dt.timezone.utc)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    else:
        now = now.astimezone(dt.timezone.utc)

    def row(pull: dict) -> dict:
        user = pull.get("user")
        return {
            "number": pull.get("number"),
            "title": pull.get("title", ""),
            "user": user.get("login", "") if isinstance(user, dict) else "",
            "created_at": pull.get("created_at", ""),
        }

    ordered = sorted(pulls, key=lambda pull: pull.get("created_at") or "")
    ages = []
    for pull in ordered:
        created_at = pull.get("created_at")
        if not created_at:
            continue
        try:
            created = _parse_iso(created_at)
        except ValueError:
            continue
        ages.append(max(0.0, (now - created).total_seconds() / 86400))
    payload = {
        "latest": [row(pull) for pull in ordered[-10:][::-1]],
        "oldest": [row(pull) for pull in ordered[:10]],
        "ages_days": ages,
    }
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT),
        help="Path to the data repository.",
    )
    parser.add_argument(
        "--repo",
        action="append",
        help=f"Repository to track (repeatable; default: {DEFAULT_REPO}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    for repo in args.repo or [DEFAULT_REPO]:
        repo_name = repo.split("/", 1)[-1]
        csv_path = os.path.join(args.cache_dir, repo_name, "pr_activity.csv")
        json_path = os.path.join(args.cache_dir, repo_name, "open_pulls.json")
        _log(f"collecting daily PR activity for {repo}")
        try:
            open_pulls = list(iter_pulls(repo, "open", token))
            now = dt.datetime.now(tz=dt.timezone.utc)
            snapshot = collect_snapshot(repo, token, now=now, open_pulls=open_pulls)
        except urllib.error.HTTPError as exc:
            url = f"{GITHUB_API}/repos/{repo}/pulls"
            if not warn_if_repository_unavailable(exc, url, repo):
                raise
            continue
        write_snapshot(csv_path, snapshot)
        write_open_pull_tables(json_path, open_pulls, now=now)
        _log(
            f"saved {csv_path}: open={snapshot['open_prs']}, "
            f"opened_7d={snapshot['opened_prs_7d']}, "
            f"closed_7d={snapshot['closed_prs_7d']}, "
            f"merged_7d={snapshot['merged_prs_7d']}, "
            f"average_open_age={snapshot['avg_open_age_days']} days"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
