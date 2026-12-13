#!/usr/bin/env bash
# Sets up the Gavel dependency: fetches the submodule if needed, checks it is at
# the commit pinned by this repository, and applies gavel_fixes.patch.
set -euo pipefail

CS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(git -C "$CS_DIR" rev-parse --show-toplevel)"
GAVEL_REL="cluster_scheduling/gavel"
GAVEL_DIR="$ROOT_DIR/$GAVEL_REL"

# 1. Make sure the gavel submodule exists
if [ ! -d "$GAVEL_DIR/scheduler" ]; then
    echo "gavel not found at $GAVEL_DIR; cloning the submodule..."
    git -C "$ROOT_DIR" submodule update --init -- "$GAVEL_REL"
else
    echo "gavel found at $GAVEL_DIR"
fi

# 2. Make sure gavel is at the pinned commit (the one recorded in this repository),
# since the patch is written against it.
# check_pinned <path relative to repo root>
check_pinned() {
    local rel="$1" expected actual
    expected="$(git -C "$ROOT_DIR" ls-files -s -- "$rel" | awk '{print $2}')"
    actual="$(git -C "$ROOT_DIR/$rel" rev-parse HEAD)"
    if [ -z "$expected" ]; then
        echo "Warning: no pinned commit recorded for $rel; skipping the check." >&2
    elif [ "$expected" != "$actual" ]; then
        echo "Error: $rel is at $actual but this repository pins $expected." >&2
        echo "Run 'git submodule update --init -- $rel' to check out the pinned commit." >&2
        exit 1
    else
        echo "$rel is at the pinned commit ${expected:0:12}."
    fi
}

check_pinned "$GAVEL_REL"

# 3. Apply local fixes to gavel (idempotent). Kept as a patch so we don't need
# to maintain a fork of the submodule.
#   gavel_fixes.patch:
#     - use Gurobi instead of ECOS / GLPK_MI in
#       scheduler/policies/max_min_fairness_water_filling.py (see README.md)
# apply_patch <repo dir> <patch file>
apply_patch() {
    local repo="$1" patch="$2"
    local git_apply="git -C $repo apply --ignore-whitespace"
    if $git_apply --reverse --check "$patch" >/dev/null 2>&1; then
        echo "$(basename "$patch") already applied."
    elif $git_apply --check "$patch" >/dev/null 2>&1; then
        echo "Applying $(basename "$patch")..."
        $git_apply "$patch"
    else
        echo "Error: $patch does not apply cleanly to $repo (partially applied or the submodule version changed)." >&2
        exit 1
    fi
}

apply_patch "$GAVEL_DIR" "$CS_DIR/gavel_fixes.patch"

echo "Gavel setup complete."
