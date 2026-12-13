#!/usr/bin/env bash
# Sets up the NCFlow dependency: fetches the submodule if needed and builds
# the external binaries (fleischer, FastCommunity) under ncflow/ext.
set -euo pipefail

TE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(git -C "$TE_DIR" rev-parse --show-toplevel)"
NCFLOW_DIR="$TE_DIR/ncflow"
POP_DIR="$TE_DIR/POP"
FLEISCHER_DIR="$NCFLOW_DIR/ext/fleischer"
FASTCOMM_DIR="$NCFLOW_DIR/ext/modularity/FastCommunity_w_GPL_v1.0.1"
POP_FASTCOMM_DIR="$POP_DIR/traffic_engineering/ext/modularity/FastCommunity_w_GPL_v1.0.1"

# 1. Make sure the ncflow lib exists (git submodule)
if [ ! -d "$NCFLOW_DIR/ext" ]; then
    echo "ncflow not found at $NCFLOW_DIR; cloning the submodule..."
    git -C "$TE_DIR" submodule update --init --recursive -- ncflow
else
    echo "ncflow found at $NCFLOW_DIR"
fi

# 2. Make sure make is installed
if ! command -v make >/dev/null 2>&1; then
    echo "Error: 'make' is not installed. Please install it (e.g. 'sudo apt install build-essential') and re-run." >&2
    exit 1
fi

# 2b. Apply local fixes to the submodules (idempotent). Kept as patches so we
# don't need to maintain forks of the submodules.
#   ncflow_fixes.patch:
#     - FastCommunity binary is named *.exe on Windows, so ncflow re-ran make on every import
#     - typo in the FastCommunity Makefile (OBJECTS substitution)
#     - networkx >= 3.0 removed community.coverage (use partition_quality)
#     - invalid string escapes (SyntaxWarning on import) in fm_partitioning.py, ncflow_edge_per_iter.py
#     - Problem.from_file accepts pathlib.Path for the topology / traffic-matrix file names
#   pop_fixes.patch (POP ships its own copy of the FastCommunity code):
#     - same FastCommunity *.exe / Makefile fixes as ncflow
#     - networkx >= 3.0 removed community.coverage (use partition_quality)
#     - invalid string escapes (SyntaxWarning on import) in fm_partitioning.py, ncflow_edge_per_iter.py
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

# Make sure a submodule is at the pinned commit (the one recorded in this
# repository), since the patches are written against it.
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

check_pinned traffic_engineering/ncflow
apply_patch "$NCFLOW_DIR" "$TE_DIR/ncflow_fixes.patch"

if [ ! -d "$POP_DIR/traffic_engineering" ]; then
    echo "POP not found at $POP_DIR; cloning the submodule..."
    git -C "$TE_DIR" submodule update --init --recursive -- POP
fi
check_pinned traffic_engineering/POP
apply_patch "$POP_DIR" "$TE_DIR/pop_fixes.patch"

# 3. Build binaries in ext/ if missing
# build_if_missing <dir> <binary name>
build_if_missing() {
    local dir="$1" bin="$2"
    if [ -x "$dir/$bin" ] || [ -x "$dir/$bin.exe" ]; then
        echo "Binary '$bin' already exists in $dir; skipping build."
    else
        echo "Binary '$bin' not found in $dir; running make..."
        make -C "$dir"
    fi
}

build_if_missing "$FLEISCHER_DIR" fl
build_if_missing "$FASTCOMM_DIR" FastCommunity_wMH
build_if_missing "$POP_FASTCOMM_DIR" FastCommunity_wMH

echo "NCFlow setup complete."
