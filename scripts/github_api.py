"""GitHub API helpers shared by the activity and download recorders."""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
import urllib.error
import urllib.request

GITHUB_API = "https://api.github.com"


def _log(message: str) -> None:
    now = dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"[{now}] {message}", flush=True)


def _parse_iso(value: str) -> dt.datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    return dt.datetime.fromisoformat(value)


def _format_iso(value: dt.datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    else:
        value = value.astimezone(dt.timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


class GitHubRateLimitError(urllib.error.HTTPError):
    """The GitHub API still rate-limits requests after bounded retries."""


def warn_if_repository_unavailable(
    exc: urllib.error.HTTPError, url: str, repository: str
) -> bool:
    """Skip a missing or inaccessible repository, but not other API failures."""
    if exc.code != 404 or exc.url.partition("?")[0] != url:
        return False
    print(
        f"WARNING: Repository {repository} is missing or inaccessible "
        f"(HTTP 404 at {url}); skipping.",
        file=sys.stderr,
        flush=True,
    )
    return True


def _rate_limit_delay(exc: urllib.error.HTTPError, attempt: int) -> float | None:
    if exc.code not in {403, 429}:
        return None
    headers = {key.lower(): value for key, value in (exc.headers or {}).items()}
    if "retry-after" in headers:
        return max(1.0, float(headers["retry-after"]))
    if headers.get("x-ratelimit-remaining") == "0":
        if "x-ratelimit-reset" in headers:
            return max(1.0, float(headers["x-ratelimit-reset"]) - time.time() + 1)
        return 60.0 * 2**attempt
    if exc.code == 429 or b"rate limit" in exc.read().lower():
        return 60.0 * 2**attempt
    return None


def _request(url: str, token: str | None) -> tuple[dict | list, dict]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "xadupre.github.io-record-build-durations",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req) as resp:  # noqa: S310 - api.github.com
                payload = json.loads(resp.read().decode("utf-8"))
                return payload, dict(resp.headers)
        except urllib.error.HTTPError as exc:
            rate_delay = _rate_limit_delay(exc, attempt)
            if rate_delay is not None:
                if attempt == 2:
                    raise GitHubRateLimitError(
                        exc.url, exc.code, exc.reason, exc.headers, None
                    ) from exc
                _log(
                    f"GitHub API rate limit (HTTP {exc.code}); waiting "
                    f"{rate_delay:.0f}s before retrying (attempt {attempt + 2}/3)"
                )
                exc.close()
                time.sleep(rate_delay)
                continue
            if exc.code not in {500, 502, 503, 504} or attempt == 2:
                raise
            delay = 2**attempt
            _log(
                f"GitHub API returned HTTP {exc.code}; retrying in {delay}s "
                f"(attempt {attempt + 2}/3)"
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def fetch_pages(url: str, token: str = "") -> list[dict]:
    """Fetch every page of a GitHub collection."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "xadupre.github.io-record-onnxruntime-release-sizes",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    result = []
    page = 1
    while True:
        request = urllib.request.Request(
            f"{url}?per_page=100&page={page}", headers=headers
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            items = json.load(response)
        if not isinstance(items, list):
            raise ValueError("Expected a GitHub API collection")
        result.extend(items)
        if len(items) < 100:
            return result
        page += 1
