#!/usr/bin/env bash
# Evaluation on a FRESH RENTED GPU machine (H100). No gpuhost specifics. NOT EXECUTED by its author (CPU tests only: --dry-run).
# Derived from results/crater15_base_eval/gpuhost_setup.sh (same pins, same flags, same sampling). Needs the author's explicit go before any real run.
#
# usage: rented_eval.sh [options] STAGE [STAGE...]
#   stages: setup fetch-tokenizer unpack check_format serve games gate transfer game_score_bot game_score_prev game_score_teacher pack stop-server all
# GAME SCORE (240 games per opponent, all evaluation maps, seat-balanced; tools/game_score): game_score_bot (vs --bot, default bot:naive:12), game_score_prev (vs the previous-stage model:
#   --prev-weights DIR, or 'base' = the Hub base; served on PORT+1, both servers then use GPU_UTIL 0.42), game_score_teacher = PAID API (Mistral Small 4): refuses without --yes-api AND --max-usd N,
#   is NEVER part of 'all' and is not in the example AUTHORISED file; every run needs the author's explicit go.
#   all = setup unpack check_format serve games [gate] [transfer unless --light] pack   (stops the server at the end)
# options (flags or env): --root DIR (~/crater-eval) --hf-cache DIR --crater-tar FILE --weights DIR --base-weights DIR --tag T --served-name N
#   --games N (240) --light N (e.g. 40: T1..T8 x N/8 maps e01..e05; no transfer unless --with-transfer) --two-stage --concurrency N --port P
#   --seed S (sampling seed for the TRANSFER stage only, games keep the original seeds; default = E0 seed 20261206; noise band: 20261217, 20261218; use a distinct --tag) --transfer-set 1275|750 --min-free-gb G (60) --dry-run --force --delete-weights-after-pack
#   --bot SPEC (bot:naive:12) --prev-weights DIR|base --yes-api --max-usd N (teacher stage only)
# PATH CONFIG (env; defaults = the old gpuhost/rented behaviour): VENV_SRV VENV_CLI (venv dirs), VLLM_CMD (default "$VENV_SRV/bin/vllm serve"; Modal: "vllm-serve", the PR 447 wrapper that already contains 'serve'),
#   CLIENT_PY (default $VENV_CLI/bin/python; Modal: python3), HF_CLI (default $VENV_SRV/bin/hf; Modal: hf), PY3 (unused name kept for stubs), CRATER_DIR (default ~/Agent/career/workspace/crater), EVAL_OUT (default $CRATER/results; Modal: on the Volume),
#   PRIVATE_ITEMS_DIR (transfer items_A/B/C.jsonl are GPQA-derived and PRIVATE: copied from here into probe/transfer_final before the transfer stage; never in git or the image), FRESH_ON_GATE_FAIL=1 (clear the eval root of an old GATE_FAIL before a rerun).
#   flags: --no-setup (drops setup, unpack, fetch_tokenizer: the image is ready) --rounds N (25) --stage2-games N (40) --transfer-limit N (transfer: evenly spaced subset, for the mini slice) --private-items DIR
# Files under ROOT: state/<stage>.done (resume), state/heartbeat (every 30 s), STOP (honoured: clients stop cleanly, resumable), vllm.log
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; HELPER="$HERE/rented_eval_helper.py"
ROOT="${CRATER_EVAL_ROOT:-$HOME/crater-eval}"; HF_CACHE="${HF_HOME:-$ROOT/hf-cache}"; CRATER_TAR=""; WEIGHTS=""; BASE_WEIGHTS=""
TAG="${TAG:-rented-eval}"; SERVED_NAME="${SERVED_NAME:-crater-model}"; GAMES=240; LIGHT=0; TWO_STAGE=0; WITH_TRANSFER=0; CONC="${GAME_CONC:-64}"; TCONC="${TRANSFER_CONC:-128}"
SEED=""; GS_SEED=""; GS_PER_TYPE=30; GCONC_OPT=""; PORT="${PORT:-8000}"; TRANSFER_SET="${TRANSFER_SET:-1275}"; MIN_FREE_GB=60; DRY=0; FORCE=0; DELETE_W=0; BOT="bot:naive:12"; PREV_WEIGHTS=""; YES_API=0; MAX_USD=""
NO_SETUP=0; ROUNDS_OPT=""; STAGE2_GAMES=40; TRANSFER_LIMIT=0; PRIVATE_ITEMS="${PRIVATE_ITEMS_DIR:-}"
VLLM_VERSION="${VLLM_VERSION:-0.32.0}"; PY_VERSION="${PY_VERSION:-3.12}"; MISTRAL_COMMON="1.13.1"; TOKENIZERS="0.23.3"; RG_VERSION="0.1.25"   # pins as gpuhost_setup.sh
MODEL_REPO="mistralai/Ministral-3-3B-Base-2512"; MODEL_REV="6f9c4b12a95b139af68670a6713616b757923735"
MIN_DRIVER_MAJOR="${MIN_DRIVER_MAJOR:-580}"; MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"; GPU_UTIL="${GPU_UTIL:-}"; MAX_SEQS="${MAX_SEQS:-128}"
if [ -z "${EXTRA_SERVE_FLAGS+x}" ]; then EXTRA_SERVE_FLAGS='--limit-mm-per-prompt {"image":0}'; fi   # the old ${X:-...{"image":0}} form appended a stray "}" when the variable WAS set)
TEMPERATURE=0.6; TOP_P=0.95; MAX_TOKENS=4096; ROUNDS=25                       # fixed evaluation sampling / SPIRAL): not options
STAGES=()
while [ $# -gt 0 ]; do case "$1" in
  --root) ROOT="$2"; shift 2;; --hf-cache) HF_CACHE="$2"; shift 2;; --crater-tar) CRATER_TAR="$2"; shift 2;; --weights) WEIGHTS="$2"; shift 2;;
  --base-weights) BASE_WEIGHTS="$2"; shift 2;; --tag) TAG="$2"; shift 2;; --served-name) SERVED_NAME="$2"; shift 2;; --games) GAMES="$2"; shift 2;;
  --light) LIGHT="$2"; shift 2;; --two-stage) TWO_STAGE=1; shift;; --with-transfer) WITH_TRANSFER=1; shift;; --concurrency) CONC="$2"; shift 2;; --port) PORT="$2"; shift 2;;
  --transfer-set) TRANSFER_SET="$2"; shift 2;; --seed) SEED="$2"; shift 2;; --game-sampling-seed) GS_SEED="$2"; shift 2;; --games-per-type) GS_PER_TYPE="$2"; shift 2;; --game-concurrency) GCONC_OPT="$2"; shift 2;; --min-free-gb) MIN_FREE_GB="$2"; shift 2;; --dry-run) DRY=1; shift;; --force) FORCE=1; shift;;
  --bot) BOT="$2"; shift 2;; --prev-weights) PREV_WEIGHTS="$2"; shift 2;; --yes-api) YES_API=1; shift;; --max-usd) MAX_USD="$2"; shift 2;;
  --no-setup) NO_SETUP=1; shift;; --rounds) ROUNDS_OPT="$2"; shift 2;; --stage2-games) STAGE2_GAMES="$2"; shift 2;; --transfer-limit) TRANSFER_LIMIT="$2"; shift 2;; --private-items) PRIVATE_ITEMS="$2"; shift 2;;
  --delete-weights-after-pack) DELETE_W=1; shift;; -h|--help) sed -n 2,24p "$0"; exit 0;; -*) echo "unknown option $1" >&2; exit 2;; *) STAGES+=("$1"); shift;; esac; done
[ ${#STAGES[@]} -gt 0 ] || { sed -n 2,24p "$0"; exit 2; }
[ -n "$GPU_UTIL" ] || { [ -n "$PREV_WEIGHTS" ] && GPU_UTIL=0.42 || GPU_UTIL=0.90; }   # two servers on one GPU (previous-stage opponent) share it
PORT_PREV=$((PORT+1))
URL="http://127.0.0.1:$PORT"; STATE="$ROOT/state"; VENV_SRV="${VENV_SRV:-$ROOT/venv-vllm}"; VENV_CLI="${VENV_CLI:-$ROOT/venv-client}"
VLLM_CMD="${VLLM_CMD:-$VENV_SRV/bin/vllm serve}"; CLIENT_PY="${CLIENT_PY:-$VENV_CLI/bin/python}"; HF_CLI="${HF_CLI:-$VENV_SRV/bin/hf}"
# GPU/vLLM sampler for the eval server (CRATER_PROFILE=0 disables; stdlib; best effort) -> $ROOT/profile/sampler.csv; stops with the script
PSAMP=; if [ "${CRATER_PROFILE:-1}" != 0 ] && [ "$DRY" != 1 ] && [ -f "$(dirname "$0")/profiling/sampler.py" ]; then mkdir -p "$ROOT" 2>/dev/null && { python3 -I "$(dirname "$0")/profiling/sampler.py" "$ROOT" --vllm-port "$PORT" >/dev/null 2>&1 & PSAMP=$!; }; trap '[ -n "$PSAMP" ] && kill -TERM $PSAMP 2>/dev/null' EXIT; fi
CRATER="${CRATER_DIR:-$HOME/Agent/career/workspace/crater}"             # crater15 and probe expect this layout; created by the unpack stage
[ "$LIGHT" -gt 0 ] && RUN_TAG="$TAG-light" || RUN_TAG="$TAG"
EVAL_OUT="${EVAL_OUT:-$CRATER/results}"; [ -n "$ROUNDS_OPT" ] && ROUNDS="$ROUNDS_OPT"
OUT_SP="$EVAL_OUT/crater15_eval_runs/$RUN_TAG"; OUT_SP2="$EVAL_OUT/crater15_eval_runs/$RUN_TAG-2"; OUT_TR="$EVAL_OUT/crater15_base_eval/transfer/$TAG"
[ -n "$WEIGHTS" ] || WEIGHTS="$ROOT/weights/model"
say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'ABORT: %s\n' "$*" >&2; exit 1; }
run() { if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; return 0; fi; "$@"; }
done_f() { echo "$STATE/$1.done"; }
is_done() { [ "$FORCE" = 0 ] && [ -f "$(done_f "$1")" ]; }
mark_done() { [ "$DRY" = 1 ] || { mkdir -p "$STATE"; date -u +%FT%TZ > "$(done_f "$1")"; }; }
stop_requested() { [ -f "$ROOT/STOP" ]; }
check_stop() { if stop_requested; then say "STOP file present ($ROOT/STOP): not starting $1"; exit 0; fi; }
heartbeat() { [ "$DRY" = 1 ] || { mkdir -p "$STATE"; printf '%s stage=%s pid=%s\n' "$(date -u +%FT%TZ)" "$1" "$$" > "$STATE/heartbeat"; }; }

# S2 (review 1213): a gate FAIL leaves STOP + done-files; a rerun would exit 0 without playing. With FRESH_ON_GATE_FAIL=1 (Modal) an old GATE_FAIL marker clears the eval root first.
fresh_after_gate_fail() { [ "$DRY" = 1 ] && return 0; { [ "${FRESH_ON_GATE_FAIL:-0}" = 1 ] && [ -f "$ROOT/GATE_FAIL" ]; } || return 0
  say "old GATE_FAIL in $ROOT: clearing state, STOP and the game outputs of $RUN_TAG for a clean rerun"; rm -rf "$STATE" "$ROOT/STOP" "$ROOT/GATE_FAIL" "$OUT_SP" "$OUT_SP2"; }
# run a client in the background, write a heartbeat every 30 s, forward STOP (ROOT/STOP) to the client's own STOP file ($2 = its out dir)
watched() { local stage="$1" outdir="$2"; shift 2
  if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; printf '\n'; return 0; fi
  mkdir -p "$outdir"; "$@" & local pid=$! n=0
  trap 'touch "$outdir/STOP"; kill -TERM $pid 2>/dev/null' TERM INT
  while kill -0 "$pid" 2>/dev/null; do
    sleep 2; n=$((n+2)); [ $((n % 30)) -eq 0 ] && heartbeat "$stage"
    if stop_requested; then touch "$outdir/STOP"; fi
  done
  wait "$pid"; local rc=$?; trap - TERM INT; heartbeat "$stage-finished"; return $rc; }

stage_setup() {
  if [ "$DRY" = 1 ]; then echo "+ (checks: nvidia-smi driver >= $MIN_DRIVER_MAJOR, >= $MIN_FREE_GB GB free)"; else
  command -v nvidia-smi >/dev/null || die "nvidia-smi not found: not a GPU machine"
  local row drv major; row="$(nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader)"; say "GPU: $row"
  drv="$(echo "$row" | awk -F', ' '{print $2}')"; major="${drv%%.*}"
  [ "${major:-0}" -ge "$MIN_DRIVER_MAJOR" ] || die "driver $drv < $MIN_DRIVER_MAJOR (CUDA 13 wheels). Set MIN_DRIVER_MAJOR=570 and CUDA12=1 for a CUDA 12.8 image (UNVERIFIED with this vLLM wheel)"
  local free; free="$(df --output=avail -BG "$HOME" | tail -1 | tr -dc 0-9)"; [ "${free:-0}" -ge "$MIN_FREE_GB" ] || die "only ${free} GB free (min $MIN_FREE_GB)"
  mkdir -p "$ROOT" "$HF_CACHE" "$STATE"; fi; export HF_HOME="$HF_CACHE"
  [ "$DRY" = 1 ] || command -v uv >/dev/null || { say "installing uv (public installer)"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
  local extra=(); [ "${CUDA12:-0}" = 1 ] && extra=(--extra-index-url https://download.pytorch.org/whl/cu128)
  [ -x "$VENV_SRV/bin/python" ] || run uv venv --python "$PY_VERSION" "$VENV_SRV"
  VIRTUAL_ENV="$VENV_SRV" run uv pip install "${extra[@]}" "vllm==$VLLM_VERSION" "mistral_common==$MISTRAL_COMMON" "tokenizers==$TOKENIZERS" huggingface_hub
  [ -x "$VENV_CLI/bin/python" ] || run uv venv --python "$PY_VERSION" "$VENV_CLI"
  VIRTUAL_ENV="$VENV_CLI" run uv pip install "reasoning-gym==$RG_VERSION"
  [ "$DRY" = 1 ] || VIRTUAL_ENV="$VENV_SRV" uv pip freeze > "$ROOT/pip_freeze.txt" 2>/dev/null || true
}
stage_fetch_tokenizer() {   # tokenizer/config files of the BASE (for a weights-only checkpoint without them); small download
  [ -n "$BASE_WEIGHTS" ] || BASE_WEIGHTS="$ROOT/weights/base-tokenizer"
  HF_HOME="$HF_CACHE" run $HF_CLI download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir "$BASE_WEIGHTS" --include 'tekken.json' 'params.json' 'config.json' 'generation_config.json' 'tokenizer*' 'special_tokens_map.json' 'chat_template.jinja'
}
stage_unpack() {
  [ -n "$CRATER_TAR" ] || die "--crater-tar FILE required (tar of crater/ code made by: python3 tools/rented_eval_helper.py mkcodetar --src crater --out FILE)"
  if [ "$DRY" = 1 ]; then echo "+ python3 $HELPER unpack --tar $CRATER_TAR --dest $CRATER"; return 0; fi
  case "$HERE" in "$CRATER"/*) [ "$FORCE" = 1 ] || die "this script lives inside $CRATER: refusing to unpack over a live tree (use --force)";; esac
  [ -f "$CRATER_TAR" ] || die "tar not found: $CRATER_TAR"; mkdir -p "$(dirname "$CRATER")"
  python3 -I "$HELPER" unpack --tar "$CRATER_TAR" --dest "$CRATER" || die "unpack incomplete (missing files listed above)"
}
stage_check_format() {
  local args=(--weights "$WEIGHTS"); [ -n "$BASE_WEIGHTS" ] && args+=(--base "$BASE_WEIGHTS" --copy-tokenizer)
  if [ "$DRY" = 1 ]; then echo "+ python3 $HELPER check-format ${args[*]}  > $ROOT/format_check.json"; FORMAT_FLAGS="--tokenizer-mode mistral --config-format mistral --load-format mistral (DRY: assumed)"; return 0; fi
  python3 -I "$HELPER" check-format "${args[@]}" > "$ROOT/format_check.json"; local rc=$?; cat "$ROOT/format_check.json"
  [ $rc = 0 ] || die "weights format not servable (see notes above)"
  FORMAT_FLAGS="$(python3 -I -c 'import json,sys;print(" ".join(json.load(open(sys.argv[1]))["flags"]))' "$ROOT/format_check.json")"
}
healthy() { curl -fsS -m 5 "$URL/health" >/dev/null 2>&1; }
stage_serve() {
  [ -n "${FORMAT_FLAGS:-}" ] || stage_check_format
  if [ "$DRY" = 0 ] && healthy; then say "server already healthy at $URL"; return 0; fi
  say "starting vllm serve ($FORMAT_FLAGS)"
  # shellcheck disable=SC2086
  if [ "$DRY" = 1 ]; then echo "+ VLLM_USE_FLASHINFER_SAMPLER=0 setsid $VLLM_CMD $WEIGHTS --served-model-name $SERVED_NAME $FORMAT_FLAGS --dtype bfloat16 --max-model-len $MAX_MODEL_LEN --gpu-memory-utilization $GPU_UTIL --max-num-seqs $MAX_SEQS --generation-config vllm --seed 20261206 --host 127.0.0.1 --port $PORT $EXTRA_SERVE_FLAGS > $ROOT/vllm.log"
    echo "+ (wait for $URL/health up to 15 min)"; echo "+ python3 $HELPER smoke --url $URL --model $SERVED_NAME --timeout 120 > $ROOT/smoke.json"; return 0; fi
  VLLM_USE_FLASHINFER_SAMPLER=0 setsid $VLLM_CMD "$WEIGHTS" --served-model-name "$SERVED_NAME" $FORMAT_FLAGS --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS" --generation-config vllm --seed 20261206 --host 127.0.0.1 --port "$PORT" $EXTRA_SERVE_FLAGS > "$ROOT/vllm.log" 2>&1 &
  echo $! > "$ROOT/vllm.pid"; local i=0
  until healthy; do sleep 5; i=$((i+5)); kill -0 "$(cat "$ROOT/vllm.pid")" 2>/dev/null || die "vllm exited; see $ROOT/vllm.log (tail: $(tail -3 "$ROOT/vllm.log" | tr '\n' ' '))"
    [ $i -lt 900 ] || die "server not healthy after 15 min"; stop_requested && { say STOP; exit 0; }; heartbeat serve-wait; done
  say "healthy after ${i}s; smoke generation"; python3 -I "$HELPER" smoke --url "$URL" --model "$SERVED_NAME" --timeout 120 | tee "$ROOT/smoke.json" || die "smoke generation failed: the checkpoint did not serve (format risk); see $ROOT/vllm.log and format_check.json"
}
stage_stop_server() {
  if [ "$DRY" = 1 ]; then echo "+ kill -TERM \$(cat $ROOT/vllm.pid)"; return 0; fi
  [ -f "$ROOT/vllm.pid" ] && kill -TERM -- "-$(cat "$ROOT/vllm.pid")" 2>/dev/null || kill -TERM "$(cat "$ROOT/vllm.pid" 2>/dev/null)" 2>/dev/null || true; rm -f "$ROOT/vllm.pid"
  [ -f "$ROOT/vllm-prev.pid" ] && { kill -TERM -- "-$(cat "$ROOT/vllm-prev.pid")" 2>/dev/null || kill -TERM "$(cat "$ROOT/vllm-prev.pid")" 2>/dev/null || true; rm -f "$ROOT/vllm-prev.pid"; }
  return 0   # the last line above returned 1 when no prev server existed -> 'stage stop_server failed' on every real run
}
# KILL_SERVER_ON_EXIT=1 (Modal/mini): a failed stage (e.g. a gate FAIL, which exits before stop-server) must not leave vLLM holding the GPU
cleanup_server() { [ -n "${PSAMP:-}" ] && kill -TERM "$PSAMP" 2>/dev/null; { [ "${KILL_SERVER_ON_EXIT:-0}" = 1 ] && [ "$DRY" = 0 ] && stage_stop_server >/dev/null 2>&1; } || true; return 0; }
trap cleanup_server EXIT
sp_cmd() {  # $1 = out dir, $2 = tag, $3 = ids (or empty)
  local c=($CLIENT_PY -I "$CRATER/crater15/base_selfplay_eval.py" run --url "$URL" --model "$SERVED_NAME" --tag "$2" --out "$1" --temperature "$TEMPERATURE" --top-p "$TOP_P" --max-tokens "$MAX_TOKENS" --rounds "$ROUNDS" --concurrency "$CONC")
  [ -n "$3" ] && c+=(--ids "$3"); [ -z "$3" ] && [ "$GAMES" -lt 240 ] && c+=(--limit "$GAMES"); printf '%s\0' "${c[@]}"; }
play() {   # $1 name, $2 out dir, $3 tag, $4 ids
  local arr=(); while IFS= read -r -d '' x; do arr+=("$x"); done < <(sp_cmd "$2" "$3" "$4")
  watched "$1" "$2" "${arr[@]}"; }
stage_games() {
  local ids=""
  if [ "$LIGHT" -gt 0 ]; then
    if [ "$DRY" = 1 ]; then ids="<ids T1..T8 x $((LIGHT/8)) maps e01..>"; else ids="$(python3 -I "$HELPER" ids --manifest "$CRATER/results/crater15_eval/manifest.json" --n "$LIGHT" --stage 1)" || die "seed guard failed"; fi
  fi
  play games "$OUT_SP" "$RUN_TAG" "$ids" || die "games exited non-zero: rerun the same command to resume"
  stop_requested && { say "STOP: games stopped; rerun to resume"; exit 0; }
  [ "$DRY" = 1 ] || [ -f "$OUT_SP/report.json" ] || die "no report.json: games incomplete (resume)"
}
stage_gate() {
  local rep="$OUT_SP/report.json" g=(python3 -I "$HELPER" gate --report "$OUT_SP/report.json"); [ "$TWO_STAGE" = 1 ] && g+=(--two-stage)
  if [ "$DRY" = 1 ]; then echo "+ ${g[*]}   # PASS=0 FAIL=1 BORDERLINE=10 (two-stage: then 40 more games e06..e10 and gate --report2)"; return 0; fi
  "${g[@]}"; local rc=$?
  if [ $rc = 10 ]; then
    say "borderline: 40 more games (e06..e10), pooled gate"; local ids; ids="$(python3 -I "$HELPER" ids --manifest "$CRATER/results/crater15_eval/manifest.json" --n "$STAGE2_GAMES" --stage 2)" || die "seed guard failed"
    play games2 "$OUT_SP2" "$RUN_TAG-2" "$ids" || die "stage 2 games failed (resume)"
    python3 -I "$HELPER" gate --report "$OUT_SP/report.json" --report2 "$OUT_SP2/report.json" --out "$OUT_SP"; rc=$?
  fi
  case $rc in 0) say "GATE_PASS";; 3) die "gate: incomplete games (resume)";; *) say "GATE_FAIL: stopping; transfer and later stages not run"; touch "$ROOT/STOP" "$ROOT/GATE_FAIL"; return 1;; esac
}
stage_transfer() {
  if [ -n "$PRIVATE_ITEMS" ]; then   # GPQA-derived items: from the private Volume only, copied next to the (public) transfer code; run_base_eval verifies their sha256 against manifest_1275.json
    if [ "$DRY" = 1 ]; then echo "+ cp $PRIVATE_ITEMS/items_{A,B,C}.jsonl $CRATER/probe/transfer_final/"; else
      for f in items_A.jsonl items_B.jsonl items_C.jsonl; do [ -f "$PRIVATE_ITEMS/$f" ] || die "private transfer items missing: $PRIVATE_ITEMS/$f (the author uploads them: modal volume put crater-private-items ...)"; cp "$PRIVATE_ITEMS/$f" "$CRATER/probe/transfer_final/$f" || die "copy of $f failed"; done; fi
  elif [ "$DRY" = 0 ] && [ ! -f "$CRATER/probe/transfer_final/items_A.jsonl" ]; then die "transfer items not present and no --private-items / PRIVATE_ITEMS_DIR"; fi
  watched transfer "$OUT_TR" $CLIENT_PY -I "$CRATER/probe/transfer_final/run_base_eval.py" run --url "$URL" --model "$SERVED_NAME" --out "$OUT_TR" --set "$TRANSFER_SET" \
    --temperature "$TEMPERATURE" --top-p "$TOP_P" --max-tokens "$MAX_TOKENS" --concurrency "$TCONC" ${SEED:+--seed "$SEED"} $([ "$TRANSFER_LIMIT" -gt 0 ] && echo "--limit $TRANSFER_LIMIT") || die "transfer exited non-zero: rerun to resume"
  stop_requested && { say "STOP: transfer stopped; rerun to resume"; exit 0; }
  return 0
}
stage_serve_prev() {   # second vLLM server (PORT+1) for the previous-stage opponent; 'base' = the Hub base at the pinned revision
  [ -n "$PREV_WEIGHTS" ] || die "--prev-weights DIR|base required for game_score_prev"
  local pw="$PREV_WEIGHTS" purl="http://127.0.0.1:$PORT_PREV"
  if [ "$pw" = base ]; then pw="$ROOT/weights/base-full"; HF_HOME="$HF_CACHE" run $HF_CLI download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir "$pw"; fi
  if [ "$DRY" = 1 ]; then echo "+ VLLM_USE_FLASHINFER_SAMPLER=0 setsid $VLLM_CMD $pw --served-model-name $SERVED_NAME-prev (format flags of that checkpoint) --gpu-memory-utilization $GPU_UTIL --seed 20261206 --port $PORT_PREV"; return 0; fi
  curl -fsS -m 5 "$purl/health" >/dev/null 2>&1 && { say "prev server already healthy"; return 0; }
  local flags; flags="$(python3 -I "$HELPER" check-format --weights "$pw" ${BASE_WEIGHTS:+--base "$BASE_WEIGHTS" --copy-tokenizer} | python3 -I -c 'import json,sys;print(" ".join(json.load(sys.stdin)["flags"]))')" || die "prev weights not servable"
  # shellcheck disable=SC2086
  VLLM_USE_FLASHINFER_SAMPLER=0 setsid $VLLM_CMD "$pw" --served-model-name "$SERVED_NAME-prev" $flags --dtype bfloat16 --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_SEQS" --generation-config vllm --seed 20261206 --host 127.0.0.1 --port "$PORT_PREV" $EXTRA_SERVE_FLAGS > "$ROOT/vllm-prev.log" 2>&1 &
  echo $! > "$ROOT/vllm-prev.pid"; local i=0
  until curl -fsS -m 5 "$purl/health" >/dev/null 2>&1; do sleep 5; i=$((i+5)); kill -0 "$(cat "$ROOT/vllm-prev.pid")" 2>/dev/null || die "prev vllm exited; see $ROOT/vllm-prev.log"; [ $i -lt 900 ] || die "prev server not healthy after 15 min"; done
}
gs_run() {   # $1 = suffix (bot|prev|teacher), $2 = opponent spec, rest = extra flags. Game score of THIS model (side A) on all 240 evaluation maps, one game per map, seats alternate (parity). Sampling = evaluation sampling.
  local suf="$1" spec="$2"; shift 2; local out="$EVAL_OUT/game_score/$TAG-vs-$suf"
  watched "game_score_$suf" "$out" $CLIENT_PY -I "$CRATER/tools/game_score/game_score.py" run --a "model:$URL@$SERVED_NAME" --b "$spec" --tag "$TAG-vs-$suf" --out "$out" \
    --per-type "$GS_PER_TYPE" --seats parity --temperature "$TEMPERATURE" --top-p "$TOP_P" --max-tokens "$MAX_TOKENS" --rounds "$ROUNDS" --concurrency "$GCONC" ${GS_SEED:+--sampling-seed "$GS_SEED"} --shot-log --reply-log "$@" || die "game_score_$suf exited non-zero: rerun to resume"
  stop_requested && { say "STOP: game_score_$suf stopped; rerun to resume"; exit 0; }
  return 0
}
GCONC="${GCONC_OPT:-${GAME_SCORE_CONC:-32}}"
stage_game_score_bot() { gs_run bot "$BOT"; }
stage_game_score_prev() { stage_serve_prev; gs_run prev "model:http://127.0.0.1:$PORT_PREV@$SERVED_NAME-prev"; }
stage_game_score_teacher() {   # PAID API: explicit flags only; the harness refuses again on its own
  [ "$YES_API" = 1 ] && [ -n "$MAX_USD" ] || die "game_score_teacher spends API money: needs --yes-api AND --max-usd N (the author's explicit go)"
  gs_run teacher teacher --yes-api --max-usd "$MAX_USD"
}
stage_pack() {
  local a=(python3 -I "$HELPER" pack --root "$ROOT" --tag "$TAG" --crater "$CRATER"); [ "$DELETE_W" = 1 ] && a+=(--delete-weights "$WEIGHTS")
  if [ "$DRY" = 1 ]; then echo "+ ${a[*]}"; return 0; fi
  "${a[@]}"; say "copy off: $ROOT/pack/$TAG-results.tar.gz (scp/rsync), then DESTROY the instance"; [ "$DELETE_W" = 1 ] || say "weights NOT deleted (use --delete-weights-after-pack)"
}

if [ "$NO_SETUP" = 1 ]; then _t=(); for _s in "${STAGES[@]}"; do case "${_s//-/_}" in setup|unpack|fetch_tokenizer) ;; *) _t+=("$_s");; esac; done; STAGES=("${_t[@]}"); [ ${#STAGES[@]} -gt 0 ] || { echo "nothing to do after --no-setup" >&2; exit 2; }; fi
[ "${STAGES[0]}" = all ] && { STAGES=(setup unpack check_format serve games); [ "$LIGHT" -gt 0 ] && STAGES+=(gate); { [ "$LIGHT" = 0 ] || [ "$WITH_TRANSFER" = 1 ]; } && STAGES+=(transfer); STAGES+=(pack stop-server); }
[ "$DRY" = 1 ] && echo "# DRY RUN: root=$ROOT crater=$CRATER weights=$WEIGHTS tag=$RUN_TAG games=$([ "$LIGHT" -gt 0 ] && echo light-$LIGHT || echo $GAMES) sampling=$TEMPERATURE/$TOP_P cap=$MAX_TOKENS"
fresh_after_gate_fail
[ "$DRY" = 1 ] || { mkdir -p "$STATE"; }
for s in "${STAGES[@]}"; do
  s="${s//-/_}"; check_stop "$s"; heartbeat "$s"
  case "$s" in
    setup|fetch_tokenizer|unpack|check_format|games|gate|transfer|game_score_bot|game_score_prev|game_score_teacher|pack) ;;
    serve|stop_server) ;; *) die "unknown stage $s" ;; esac
  if [ "$s" != serve ] && [ "$s" != stop_server ] && [ "$s" != check_format ] && is_done "$s-$RUN_TAG" && [ "$s" != setup ]; then say "stage $s already done (done-file); --force to redo"; continue; fi
  if [ "$s" = setup ] && is_done setup; then say "setup done"; continue; fi
  say "== stage $s"
  "stage_$s" || { say "stage $s failed"; exit 1; }
  case "$s" in setup) mark_done setup;; serve|stop_server|check_format) ;; *) mark_done "$s-$RUN_TAG";; esac
done
say "all requested stages finished"
