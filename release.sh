#!/usr/bin/env bash

set -euxo pipefail

cd "$(dirname "$0")"
tag=$1

uv sync --all-extras
uv run ruff check --fix .
uv run ruff format .
uv run pytest
uv run mypy
uv run bandit -r src/appendmuch/ -c pyproject.toml

git add .
git commit -m "Release $tag"
git tag -a "$tag" -m "Release $tag"

# Build from the tag with consistent timestamps and file modes.
SOURCE_DATE_EPOCH="$(git log -1 --format=%ct "refs/tags/$tag")"
export SOURCE_DATE_EPOCH
umask 022
src="$(mktemp -d)"
trap 'rm -rf "$src"' EXIT
git -c tar.umask=0022 archive "refs/tags/$tag" | tar -x -C "$src"
uv build --wheel --clear --out-dir "$PWD/dist" "$src"
uv run twine check --strict dist/appendmuch-*.whl

git push --atomic origin HEAD "refs/tags/$tag"
echo OK
