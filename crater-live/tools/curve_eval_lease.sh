#!/usr/bin/env bash
# GPU-register keeper for the curve eval queue. Runs on a host where `gpu` works (evalhost), NOT on gpuhost (gpuhost cannot reach the register).
# Protocol on gpuhost (~/crater-eval/curve/): queue writes NEED_GPU -> keeper claims (never queues: --no-queue) -> writes GRANTED; heartbeat every 10 s loop (register call every 30 s);
# the author STOP / HOLD / lease lost -> keeper removes GRANTED + writes LEASE_LOST (queue stops games, kills vLLM, exits within ~60 s), then releases.
# NEVER re-claims while a STOP/HOLD is active (waits for RESUME). SIGTERM/SIGHUP/SIGINT: drop the lease cleanly and exit. LEASE_FAKE_STOP=/path/file: test hook (file exists = STOP active).
# Also mirrors the the author-side flag ~/crater-modal-stage/GPUHOST_PLAY (the private host, optional) -> gpuhost ~/GPUHOST_PLAY. Run in tmux 'curveeval-lease':  bash tools/curve_eval_lease.sh
set -uo pipefail
AS="${LEASE_AS:-curve-eval-queue}"; C='$HOME/crater-eval/curve'; held=0; last_hb=0; last_need=0; FAKE="${LEASE_FAKE_STOP:-/nonexistent}"
G() { gpu "$@" --as "$AS" 2>&1; }
R() { ssh -o BatchMode=yes -o ConnectTimeout=8 -o ControlMaster=no -o ControlPath=none gpuhost "$1" 2>/dev/null; }
blocked() { [ -e "$FAKE" ] && return 0; gpu status 2>&1 | grep -q "STOP REQUESTED\|^HOLD"; }
drop() { R "rm -f $C/GRANTED; touch $C/LEASE_LOST"; G release >/dev/null; held=0; }
bye() { echo "[$(date +%T)] signal: dropping lease and exiting"; drop; exit 0; }
trap bye TERM INT HUP
while :; do
  sleep 10 & wait $!
  R "test -f $C/NEED_GPU"; need=$?
  if [ $held = 0 ]; then
    [ $need = 0 ] || continue
    if blocked; then echo "[$(date +%T)] STOP/HOLD active: not claiming"; sleep 20 & wait $!; continue; fi
    out=$(G claim "curve eval (3b checkpoint)" --eta 60m --no-queue); echo "[$(date +%T)] claim: $out"
    case "$out" in *"LEASE granted"*) R "touch $C/GRANTED"; held=1; last_hb=$(date +%s); last_need=$(date +%s);; esac
  else
    if [ $need = 0 ]; then last_need=$(date +%s)
    elif [ $(( $(date +%s) - last_need )) -ge 90 ]; then echo "[$(date +%T)] idle 90 s: release"; R "rm -f $C/GRANTED"; G release >/dev/null; held=0; continue; fi   # grace: back-to-back checkpoints keep the lease
    if blocked; then echo "[$(date +%T)] STOP/HOLD: release"; drop; continue; fi
    if [ $(( $(date +%s) - last_hb )) -ge 30 ]; then hb=$(G heartbeat); last_hb=$(date +%s); [ "$hb" = ok ] || { echo "[$(date +%T)] lease lost ($hb)"; drop; }; fi
  fi
done
