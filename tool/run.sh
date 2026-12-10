#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <proteomes.tar> <out.tsv> <threads>" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTEOMES_TAR="$1"
OUT_TSV="$2"
THREADS="$3"

if [ ! -x "$SCRIPT_DIR/kladon" ]; then
    "$SCRIPT_DIR/build.sh"
fi

exec "$SCRIPT_DIR/kladon" "$PROTEOMES_TAR" "$OUT_TSV" "$THREADS"
