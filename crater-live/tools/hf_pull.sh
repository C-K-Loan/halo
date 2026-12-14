#!/usr/bin/env bash
# hf_pull.sh MODEL_REPO REVISION DEST gpuhost evaluation path). Downloads ONE model (about 7.7 GB) from Hugging Face and verifies every file's size and sha256 against the repo (LFS sha256).
# Needs `hf` (huggingface_hub) on PATH; HF_TOKEN for a private repo. Uses hf_transfer if installed. Subfolders (ckpt/step-NNNN/) come too unless HF_PULL_INCLUDE limits it (e.g. HF_PULL_INCLUDE='*.safetensors *.json tokenizer* tekken.json').
# Then evaluate on gpuhost:  tools/rented_eval.sh --weights DEST --base-weights <base dir> ... (see tools/README.md).  NOT RUN by its author.
set -euo pipefail
[ $# -eq 3 ] || { sed -n 2,5p "$0"; exit 2; }
REPO="$1"; REV="$2"; DEST="$3"; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -c 'import hf_transfer' 2>/dev/null && export HF_HUB_ENABLE_HF_TRANSFER=1 || echo "[hf_pull] hf_transfer not installed: normal download speed"
mkdir -p "$DEST"
INC=(); [ -n "${HF_PULL_INCLUDE:-}" ] && { read -r -a INC <<< "--include ${HF_PULL_INCLUDE}"; }
hf download "$REPO" --revision "$REV" --local-dir "$DEST" "${INC[@]}"
python3 -I "$HERE/hf_upload.py" verify-dir --repo-id "$REPO" --revision "$REV" --dest "$DEST" && echo "[hf_pull] verified: sizes and sha256 equal the repo ($REPO @ $REV)"
