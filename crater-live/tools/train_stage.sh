#!/usr/bin/env bash
# ONE training stage = pre-steps + the Halo launch. Called by the queue (results/configs/lineage_queue.yaml). NOT RUN, needs the author's explicit go.
#   train_stage.sh sft|rl STAGE CONFIG_TEMPLATE RUN_DIR PARENT_RUN_DIR|- [DATA_FILE ...]
# Pre-steps (every stage): resolved config = template with @@CRATER@@ @@OUT@@ @@PARENT@@ @@CHAT_TEMPLATE@@ filled -> RUN_DIR/config.yaml;
#   tools/prestep.py -> RUN_DIR/provenance/ (config copy + sha, env versions, sha256 of DATA_FILEs, code snapshot manifest path + sha).
# Halo forms (cited): SFT   torchrun --nproc_per_node=1 scripts/training/sft.py CONFIG      (halo-private/examples/sft/ministral3/ministral3-8b-ultrachat-full.yaml:7)
#                     RL    torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py CONFIG after a vLLM server on ANOTHER GPU
#                           (examples/grpo/environmental/environmental-grpo-template.yaml:2-3; same GPU = NCCL init stall, agent-docs/training-methods/async-grpo/troubleshooting.md:16)
set -euo pipefail
KIND=$1; STAGE=$2; TPL=$3; RUN=$4; PARENT=$5; shift 5; DATA=("$@")
CRATER=$(cd "$(dirname "$0")/.." && pwd); HALO=${HALO_DIR:-$CRATER/../halo-private}; [ -d "$HALO" ] || HALO=$(cd "$CRATER/.." && pwd)   # public layout: Halo is the repo root next to crater-live/
SEED=20261212; DATA_SEED=20261213; VLLM_SEED=20261214; PORT=${VLLM_PORT:-8000}
export HALO_PERSAMPLE_LOG=1 HALO_RUN_ID=$STAGE PYTHONHASHSEED=$SEED
# Supervisor fix (mini attempt 3): halo refuses episode_timeout (T4: 2400 s) >= the NCCL watchdog (default 30 min); needs >= 15 min margin above it. RL only, infra timeout, no science change.
[ "$KIND" != rl ] || export DIST_NCCL_TIMEOUT_MINUTES=${DIST_NCCL_TIMEOUT_MINUTES:-60}
mkdir -p "$RUN"; RUN=$(cd "$RUN" && pwd)
# code marker (which crater_p1 the container really runs: sha + presence of the opponent-reply logging); printed into the stage log and written next to the run so t4b_watch can check it on the Volume
MARK="crater_p1/core.py sha256=$(sha256sum "$CRATER/crater_p1/core.py" | cut -c1-16) OPP_LOG_ON_lines=$(grep -c OPP_LOG_ON "$CRATER/crater_p1/core.py") halo_env_log_opp_lines=$(grep -c _log_opp "$CRATER/crater_p1/halo_env.py") CRATER_OPP_LOG=${CRATER_OPP_LOG:-default-on} halo_stamp=$(head -c 60 "$CRATER/tools/halo_git_sha.txt" 2>/dev/null | tr '\n' ' ') hp_core_sha=$(sha256sum "$CRATER/crater_p1_hp/core.py" 2>/dev/null | cut -c1-16)"
echo "[crater] code marker: $MARK"; echo "$MARK" > "$RUN/code_marker.txt" || true
IFS=, read -r TRAIN_GPU SERVER_GPU <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
# provenance from the first step (halo git sha / baked stamp, pip freezes, checkpoint sha256 manifest, tokens seen per update): background sampler, best effort, read-only on the trainer files
if [ "${CRATER_PROVENANCE_SAMPLER:-1}" != 0 ]; then python3 -I "$CRATER/tools/provenance_sampler.py" "$RUN" >> "$RUN/provenance_sampler.log" 2>&1 & PROVS=$!; fi
# profiling (CRATER_PROFILE=0 disables): background sampler -> $RUN/profile/sampler.csv; at exit: update rows (post-hoc from Halo's tables), stage record, summary. Best effort, never fails the stage.
PROF=$CRATER/tools/profiling; PSAMP=; PROF_DONE=0
if [ "${CRATER_PROFILE:-1}" != 0 ]; then python3 -I "$PROF/sampler.py" "$RUN" --vllm-port "$PORT" >/dev/null 2>&1 & PSAMP=$!; fi
prof_finish() {
  [ "$PROF_DONE" = 1 ] && return 0; PROF_DONE=1; local RC=${1:-0}
  [ -n "${SRV:-}" ] && kill "$SRV" 2>/dev/null || true
  # stop event (rc, signal, last update row, last checkpoint), mirror of Halo's ckpt/ logs into $RUN/metrics (copy_off skips ckpt/), log audit table. Best effort, never fails the stage.
  { python3 "$CRATER/tools/provenance.py" stop "$RUN" --rc "$RC" --why "${SIGNALED:-exit}"; python3 "$CRATER/tools/log_export.py" "$RUN"
    python3 "$CRATER/tools/log_audit.py" "$RUN" --json "$RUN/provenance/log_audit.json" $([ "$RC" = 0 ] && echo --expect-final) > "$RUN/provenance/log_audit.txt" 2>&1; } >/dev/null 2>&1 || true
  [ -n "$PSAMP" ] && { kill -TERM "$PSAMP" 2>/dev/null; wait "$PSAMP" 2>/dev/null; } || true
  [ -n "${PROVS:-}" ] && { python3 -I "$CRATER/tools/provenance_sampler.py" "$RUN" --once --settle 5 >> "$RUN/provenance_sampler.log" 2>&1 || true; kill -TERM "$PROVS" 2>/dev/null; wait "$PROVS" 2>/dev/null; } || true
  [ "${CRATER_PROFILE:-1}" = 0 ] && return 0
  mkdir -p "$RUN/profile"; NG=1; [ "$KIND" = rl ] && NG=2
  { python3 -I "$PROF/update_rows.py" "$RUN" && python3 -I "$PROF/stage_record.py" "$RUN" --t-start "${T_SCRIPT%.*}" --gpus "$NG" --label "$STAGE" && python3 -I "$PROF/summarize.py" "$RUN"; } >> "$RUN/profile/profile.log" 2>&1 || true
}
trap 'prof_finish $?' EXIT
trap 'SIGNALED=SIGTERM; exit 143' TERM      # preemption / modal_app killpg: the EXIT trap then logs the stop event with why=SIGTERM
trap 'SIGNALED=SIGINT; exit 130' INT

latest_ckpt() { ls -d "$1"/checkpoint-* 2>/dev/null | sort -V | tail -1; }
# phase seconds for the rescaler -> $RUN/phase_times.json (prestep_s, vllm_start_s, trainer_wall_s); also in the log. No effect on the training path.
T_SCRIPT=$(date +%s.%N); VLLM_START_S=0; PRESTEP_S=0; TRAIN_S=0
secs() { python3 -c "print(round($2-$1,1))"; }

# --- chat template (the one base wrapper) ---
python3 - "$CRATER" "$RUN/base_chat_template.jinja" <<'PY'
import sys; sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True
from crater15 import base_wrapper as W
open(sys.argv[2], "w").write(W.CHAT_TEMPLATE_JINJA)
PY
# --- parent weights (derived, no placeholder) ---
PARENT_W=
if [ "$PARENT" != "-" ]; then
  PARENT_W=${PARENT_CKPT:-$(latest_ckpt "$PARENT/ckpt")}; [ -n "$PARENT_W" ] && [ -d "$PARENT_W" ] || { echo "no parent checkpoint under $PARENT/ckpt" >&2; exit 2; }
  echo "$PARENT_W" > "$RUN/PARENT_PATH"
fi
# --- stage inputs made here ---
if grep -q selfplay_prompts "$TPL"; then   # sampler rows only; the env draws every map from run_seed (4,000 rows >= 100 updates x 16 blocks, with room for the 200 continuation)
  python3 -c "import json,sys; open(sys.argv[1],'w').write(''.join(json.dumps({'id':i,'prompt':'selfplay'})+'\n' for i in range(4000)))" "$RUN/selfplay_prompts.jsonl"
fi
if grep -q 'train.halo.jsonl' "$TPL" && [ ! -f "$CRATER/results/crater_q_dataset_v2/train.halo.jsonl" ]; then
  (cd "$CRATER" && python3 -m crater_q.halo_env results/crater_q_dataset_v2/train.jsonl results/crater_q_dataset_v2/train.halo.jsonl)
fi
# ONE-FLAG filter. environment_kwargs.question_keep_bands: <kept_bands.json> (null = off = all groups). On: the train rows of the kept groups only (held-out untouched) -> $RUN/train.keep.halo.jsonl, used as the dataset.
KEEP_BANDS=$(python3 - "$TPL" "$CRATER" <<'PY'
import re, sys
m = re.search(r'^\s+question_keep_bands:\s*"?([^"\s#]+)"?', open(sys.argv[1]).read(), re.M); v = m.group(1) if m else ""
print("" if v in ("null", "~", "None") else v.replace("@@CRATER@@", sys.argv[2]))
PY
)
if [ -n "$KEEP_BANDS" ]; then
  [ -f "$KEEP_BANDS" ] || { echo "question_keep_bands file $KEEP_BANDS missing" >&2; exit 2; }
  (cd "$CRATER" && python3 -m crater_q.groups filter --rows results/crater_q_dataset_v2/train.jsonl --kept "$KEEP_BANDS" --out "$RUN/train.keep.jsonl" && python3 -m crater_q.halo_env "$RUN/train.keep.jsonl" "$RUN/train.keep.halo.jsonl") | tee "$RUN/question_keep_bands.log"
fi
sed -e "s|@@CRATER@@|$CRATER|g" -e "s|@@OUT@@|$RUN|g" -e "s|@@PARENT@@|$PARENT_W|g" -e "s|@@CHAT_TEMPLATE@@|$RUN/base_chat_template.jinja|g" "$TPL" > "$RUN/config.yaml"
[ -z "$KEEP_BANDS" ] || sed -i "s|^- \".*train.halo.jsonl\".*|- \"$RUN/train.keep.halo.jsonl\"|" "$RUN/config.yaml"
BASE_REV=6f9c4b12a95b139af68670a6713616b757923735   # Hub base pin (preflight checks it equals T2_sft.yaml model_revision)
if grep -Eq '^model_name_or_path: *"?mistralai/' "$RUN/config.yaml" && ! grep -Eq "^model_revision: *$BASE_REV" "$RUN/config.yaml"; then echo "config names the Hub base without model_revision $BASE_REV" >&2; exit 2; fi
if grep -q '@@' "$RUN/config.yaml"; then echo "unfilled @@ placeholder in $RUN/config.yaml" >&2; exit 2; fi
# preemption resume (modal_app.py): RESUME_FROM=<checkpoint dir with a verified full state> appends resume_from_checkpoint to the resolved config (UNVERIFIED that a duplicate/appended key is read: smoke S5k proves it)
if [ -n "${RESUME_FROM:-}" ]; then printf 'resume_from_checkpoint: "%s"\n' "$RESUME_FROM" >> "$RUN/config.yaml"; fi
python3 "$CRATER/tools/prestep.py" --stage "$STAGE" --run-dir "$RUN" --config "$RUN/config.yaml" --files "${DATA[@]}"
# provenance (git sha, tree hash, data sha256, seeds, hardware, pip freeze, RESOLVED config) + events.jsonl start/resume line. Best effort.
CUDA_VISIBLE_DEVICES=$TRAIN_GPU python3 "$CRATER/tools/provenance.py" start "$RUN" --stage "$STAGE" --kind "$KIND" --config "$RUN/config.yaml" --halo "$HALO" --crater "$CRATER" \
    ${RESUME_FROM:+--resume-from "$RESUME_FROM"} --seed $SEED --data-seed $DATA_SEED --vllm-seed $VLLM_SEED || true
PRESTEP_S=$(secs "$T_SCRIPT" "$(date +%s.%N)")
cd "$HALO"; T_TRAIN0=$(date +%s.%N)
if [ "$KIND" = sft ]; then
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$TRAIN_GPU torchrun --nproc_per_node=1 scripts/training/sft.py "$RUN/config.yaml"
else
  MODEL=$PARENT_W
  CUDA_VISIBLE_DEVICES=$SERVER_GPU ${VLLM_CMD:-vllm serve} "$MODEL" --served-model-name crater --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.85 \
      --generation-config vllm --seed $VLLM_SEED --chat-template "$RUN/base_chat_template.jinja" --return-tokens-as-token-ids \
      --logprobs-mode processed_logprobs --weight-transfer-config '{"backend":"nccl"}' --host 127.0.0.1 --port "$PORT" > "$RUN/vllm.log" 2>&1 &
  SRV=$!; trap 'RC=$?; kill $SRV 2>/dev/null || true; prof_finish $RC' EXIT; T_VLLM0=$(date +%s.%N)
  for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; kill -0 $SRV 2>/dev/null || { echo "vllm died, see $RUN/vllm.log" >&2; exit 3; }; sleep 5; done
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "vllm not healthy after 10 min" >&2; exit 3; }
  VLLM_START_S=$(secs "$T_VLLM0" "$(date +%s.%N)"); echo "[phase] vllm_start_s=$VLLM_START_S"; T_TRAIN0=$(date +%s.%N)
  CUDA_VISIBLE_DEVICES=$TRAIN_GPU torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py "$RUN/config.yaml"
fi
TRAIN_S=$(secs "$T_TRAIN0" "$(date +%s.%N)"); echo "[phase] prestep_s=$PRESTEP_S trainer_wall_s=$TRAIN_S"
printf '{"prestep_s": %s, "vllm_start_s": %s, "trainer_wall_s": %s}\n' "$PRESTEP_S" "$VLLM_START_S" "$TRAIN_S" > "$RUN/phase_times.json"
F=$(latest_ckpt "$RUN/ckpt"); [ -n "$F" ] || { echo "no checkpoint written" >&2; exit 4; }
# SFT only: the final checkpoint must be complete (config.json + non-empty safetensors, global_step == max_steps) BEFORE FINAL_PATH/DONE/gate/upload
[ "$KIND" != sft ] || python3 -I "$CRATER/tools/check_final_ckpt.py" "$F" || exit 4
echo "$F" > "$RUN/FINAL_PATH"; echo "final checkpoint $F"
