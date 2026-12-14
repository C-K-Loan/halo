#!/usr/bin/env bash
# space_sync.sh: idempotent deploy of two folders of this repo to two Hugging Face Spaces (run from anywhere, e.g. cron).
#   SPACE_PLAY_REPO=<user>/agent-armageddon-play   <- crater-live/hf_spaces/play    (Gradio ZeroGPU Space)
#   SITE_REPO=<user>/agent-armageddon-report       <- crater-live/hf_spaces/report  (static Space)
# Optional: CRATER_SPACE_ROOT = folder for log, lock and state (default $HOME/.crater-space-sync); HF_BIN = hf CLI.
# DRY_RUN=1 is the DEFAULT: prints what would be uploaded (file diff against the last uploaded manifest). Uploads only with CRATER_SYNC_LIVE=1.
# Token: env HF_TOKEN or $HF_HOME/token or ~/.cache/huggingface/token (live mode refuses without it). Hard stop: nothing happens after 2026-12-14 08:50 Europe/Paris.
# Skips a dir whose sha256 manifest equals the last uploaded one. Lock file against overlap. Never uploads outside the two dirs. Flag --once = run one pass (the default; accepted for cron clarity).
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; SPACES="$REPO_ROOT/crater-live/hf_spaces"
ROOT="${CRATER_SPACE_ROOT:-$HOME/.crater-space-sync}"; LOG="$ROOT/sync.log"; LOCK="$ROOT/.sync.lock"; STATE="$ROOT/.sync-state"
CUTOFF_EPOCH=$(TZ=Europe/Paris date -d '2026-12-14 08:50:00' +%s)
HF="${HF_BIN:-$(command -v hf || echo "$HOME/.local/bin/hf")}"
mkdir -p "$ROOT" "$STATE"
log() { echo "[$(TZ=Europe/Paris date '+%F %T %Z')] $*" | tee -a "$LOG"; }
for a in "$@"; do case "$a" in --once) ;; *) echo "unknown flag $a (only --once)"; exit 2;; esac; done

if [ "$(date +%s)" -ge "$CUTOFF_EPOCH" ] && [ -z "${CRATER_SYNC_IGNORE_CUTOFF_FOR_TEST:-}" ]; then log "past cutoff 2026-12-14 08:50 Europe/Paris: doing nothing"; exit 0; fi
exec 9>"$LOCK"; flock -n 9 || { log "another sync is running (lock $LOCK): skip"; exit 0; }

LIVE=0; [ "${CRATER_SYNC_LIVE:-0}" = "1" ] && LIVE=1
if [ "$LIVE" = 1 ]; then
  for _tf in "${HF_HOME:-/nonexistent}/token" "$HOME/.cache/huggingface/token"; do
    if [ -z "${HF_TOKEN:-}" ] && [ -s "$_tf" ]; then HF_TOKEN="$(cat "$_tf")"; fi
  done
  [ -n "${HF_TOKEN:-}" ] || { log "REFUSED: live mode needs a Hugging Face token (env HF_TOKEN, $HF_HOME/token or ~/.cache/huggingface/token); none found"; exit 3; }
  [ -x "$HF" ] || { log "REFUSED: hf CLI not found ($HF)"; exit 3; }
  export HF_TOKEN
else log "DRY RUN (set CRATER_SYNC_LIVE=1 to upload)"; fi

manifest() {   # sha256 of every file under $1 (relative paths, sorted), caches/venvs excluded
  ( cd "$1" && find . -type f ! -path '*/__pycache__/*' ! -path '*/.pytest_cache/*' ! -path './.git/*' ! -name '*.pyc' ! -name '.DS_Store' -print0 | sort -z | xargs -0 sha256sum )
}

sync_one() {   # name dir repo
  local name="$1" dir="$2" repo="$3"
  [ -n "$repo" ] || { log "$name: repo env var not set: skipped"; return 0; }
  local real; real="$(realpath "$dir" 2>/dev/null)" || { log "$name: $dir missing: skipped"; return 0; }
  case "$real" in "$(realpath "$SPACES")"/play|"$(realpath "$SPACES")"/report) ;; *) log "$name: $real is outside the allowed dirs: REFUSED"; return 1;; esac
  local new="$STATE/$name.new" old="$STATE/$name.last"
  manifest "$real" > "$new"
  if [ -f "$old" ] && cmp -s "$new" "$old"; then log "$name: unchanged since last upload: skip"; return 0; fi
  if [ "$LIVE" = 0 ]; then
    log "$name: would upload $real -> $repo (space); files changed vs last upload:"
    if [ -f "$old" ]; then diff "$old" "$new" | grep '^[<>]' | sed 's/^/    /' | tee -a "$LOG" | head -40; else sed 's/^/    new: /' "$new" | head -40 | tee -a "$LOG"; fi
    return 0
  fi
  log "$name: uploading $real -> $repo"
  if "$HF" upload "$repo" "$real" . --repo-type space --exclude '__pycache__/*' --exclude '*.pyc' --exclude '.pytest_cache/*' --commit-message "sync $(TZ=Europe/Paris date '+%F %T')" >> "$LOG" 2>&1; then
    mv "$new" "$old"; log "$name: uploaded OK"
  else log "$name: UPLOAD FAILED (see log above); will retry next run"; return 1; fi
}

rc=0
sync_one play "$SPACES/play" "${SPACE_PLAY_REPO:-}" || rc=1
sync_one report "$SPACES/report" "${SITE_REPO:-}" || rc=1
exit $rc
