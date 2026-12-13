#!/usr/bin/env bash
# Downloads the NCFlow paths and traffic matrices into ncflow/.
# Replacement for ncflow/download.sh, which no longer works: Google Drive now
# serves a virus-scan warning page for large files and moved the download to
# drive.usercontent.google.com, so the old confirm-token scraping finds nothing.
set -euo pipefail

TE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCFLOW_DIR="$TE_DIR/ncflow"

if [ ! -f "$NCFLOW_DIR/download.sh" ]; then
    echo "ncflow not found at $NCFLOW_DIR; run ./setup_ncflow.sh first." >&2
    exit 1
fi
for tool in curl unzip; do
    command -v "$tool" >/dev/null 2>&1 || { echo "Error: '$tool' is not installed." >&2; exit 1; }
done

# Same file ids as ncflow/download.sh
PATHS_ID=1kmWab5GUHKLwTIbefKVThsMSdwh953bh
TMS_ID=1cX9pzQmUXjArFU0q3SbwRN6WT5tb9B4I

# fetch <file id> <zip filename>
fetch() {
    local id="$1" zip="$2"
    echo "Downloading $zip ..."
    curl -fL --progress-bar -o "$zip" \
        "https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t"
    # Guard against Google returning an HTML error/warning page instead of a zip
    if ! unzip -tq "$zip" >/dev/null 2>&1; then
        echo "Error: $zip is not a valid zip file (Google Drive may have changed again)." >&2
        rm -f "$zip"
        exit 1
    fi
    unzip -q -o "$zip"
    rm -f "$zip"
    echo "Extracted $zip"
}

cd "$NCFLOW_DIR"
fetch "$PATHS_ID" paths.zip
fetch "$TMS_ID" traffic-matrices.zip
echo "Done."
