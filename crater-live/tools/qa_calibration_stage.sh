#!/usr/bin/env bash
# QA calibration of the T2 weights = serve them with the SAME helper as the gate (rented_eval.sh serve), run tools/qa_calibration.py on the live server, stop the server. gpuhost- and Modal-runnable.
# usage: qa_calibration_stage.sh --weights DIR --root EVAL_ROOT --out OUTDIR [--k 15] [--n 10] [--stages "check_format serve"] [-- extra rented_eval.sh options]
#   defaults: K=15 questions per group x 10 answers (16 groups, up to 2,400 answers; K is capped by the smallest group of the held-out set, see calibration_report.md); --k 5 = 800 answers.
#   Estimate: 800 answers about 12.7 min on a 3090 (base, measured); on an H100 about 2-4 min, so 2,400 about 6-12 min (+ server start 3-5 min). The larger K=15 is the default on the H100 (mid estimate 9 min < 10); on a 3090 use --k 5.
# The server is stopped at the end whatever happens; the exit code is the calibration's (1 = a request failed): the queue treats the stage as OPTIONAL.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); RE="$HERE/rented_eval.sh"
WEIGHTS=; ROOT=; OUT=; K=15; N=10; STAGES="check_format serve"; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in --weights) WEIGHTS=$2; shift 2;; --root) ROOT=$2; shift 2;; --out) OUT=$2; shift 2;; --k) K=$2; shift 2;; --n) N=$2; shift 2;; --stages) STAGES=$2; shift 2;; --) shift; EXTRA=("$@"); break;; *) echo "unknown option $1" >&2; exit 2;; esac; done
[ -n "$WEIGHTS" ] && [ -n "$ROOT" ] && [ -n "$OUT" ] || { echo "need --weights --root --out" >&2; exit 2; }
PORT=${PORT:-8000}; SERVED=${SERVED_NAME:-crater-model}; mkdir -p "$OUT"
stop() { bash "$RE" --root "$ROOT" --weights "$WEIGHTS" --tag T2qa "${EXTRA[@]}" stop-server >/dev/null 2>&1 || true; }
trap stop EXIT
bash "$RE" --root "$ROOT" --weights "$WEIGHTS" --tag T2qa --served-name "$SERVED" --port "$PORT" "${EXTRA[@]}" $STAGES || { echo "server did not come up" >&2; exit 3; }
python3 -I "$HERE/qa_calibration.py" --endpoint "http://127.0.0.1:$PORT" --model "$SERVED" --wrapper base --k "$K" --n "$N" --out "$OUT"
