#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 DATA_REPOSITORY COMMIT_MESSAGE PATHSPEC..." >&2
    exit 2
fi

data_repo=$(cd -- "$1" && pwd -P)
message=$2
shift 2
repo_root=$(git -C "$data_repo" rev-parse --show-toplevel)
if [[ $(cd -- "$repo_root" && pwd -P) != "$data_repo" ]]; then
    echo "Data repository path must be its checkout root." >&2
    exit 1
fi
origin_url=$(git -C "$data_repo" config --get remote.origin.url)
case "$origin_url" in
    https://github.com/xadupre/_public_data|\
    https://github.com/xadupre/_public_data.git|\
    git@github.com:xadupre/_public_data|\
    git@github.com:xadupre/_public_data.git|\
    ssh://git@github.com/xadupre/_public_data|\
    ssh://git@github.com/xadupre/_public_data.git)
        ;;
    *)
        echo "Refusing to commit unexpected repository: ${origin_url}" >&2
        exit 1
        ;;
esac
if [[ $(git -C "$data_repo" branch --show-current) != main ]]; then
    echo "Data updates must be committed on main." >&2
    exit 1
fi
if ! git -C "$data_repo" diff --cached --quiet; then
    echo "Refusing to publish pre-existing staged changes." >&2
    exit 1
fi
git -C "$data_repo" config user.name "github-actions[bot]"
git -C "$data_repo" config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git -C "$data_repo" add -A -- "$@"
if git -C "$data_repo" diff --cached --quiet; then
    echo "No data changes to commit."
    exit 0
fi
git -C "$data_repo" commit -m "$message"

for ((attempt = 1; attempt <= 5; attempt++)); do
    if output=$(git -C "$data_repo" push origin HEAD:main 2>&1); then
        printf '%s\n' "$output"
        exit 0
    else
        status=$?
    fi
    printf '%s\n' "$output" >&2
    if ! grep -Eiq 'non-fast-forward|fetch first|stale info|cannot lock ref|failed to update ref' <<<"$output"; then
        exit "$status"
    fi
    if ((attempt == 5)); then
        exit "$status"
    fi
    git -C "$data_repo" fetch origin main
    if ! git -C "$data_repo" rebase origin/main; then
        git -C "$data_repo" rebase --abort
        echo "Conflicting data updates; refusing to overwrite newer data." >&2
        exit 1
    fi
done
