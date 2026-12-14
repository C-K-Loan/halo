#!/usr/bin/env bash
# pull_results.sh RUN_ID STAGE[,STAGE...] [--with-private] run on the private host). Pulls the small result artifacts (logs, json, STOP reports, configs, provenance, eval summaries) of the stages from the Modal Volume
# `crater` via `modal volume get`, verifies sha256 against COPYOFF_MANIFEST.json and writes results/modal_runs/RUN_ID/PULLED_OK only if every stage verified. Weights are NOT pulled here (Hugging Face: tools/hf_pull.sh).
# --with-private also pulls the transfer per-item outputs (GPQA-derived: THIS HOST ONLY, never HF). Uses the modal CLI (no new account use beyond the read). NOT RUN by its author.
set -euo pipefail
[ $# -ge 2 ] || { sed -n 2,5p "$0"; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; RUN="$1"; ST="$2"; shift 2; EXTRA=(); [ "${1:-}" = "--with-private" ] && EXTRA=(--with-private)
exec python3 -I "$HERE/copy_off.py" pull --run-id "$RUN" --stages "$ST" --dest "$HERE/../results/modal_runs" "${EXTRA[@]}"
