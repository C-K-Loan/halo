#!/usr/bin/env python3
"""Modal wrapper for the Crater lineage design v1 of. NOT RUN: written against the documented Modal API and
tested only with a stub `modal` module (tools/test_modal_app.py). Everything Modal-specific is UNPROVEN until the first real run.

Local queue runner (STOP, heartbeat, AUTHORISED, usd cap stay LOCAL) calls, per stage, NOT detached:
    modal run tools/modal_app.py::run_stage --stage T4_selfplay --run-id lineage1      (see results/configs/lineage_queue_modal.yaml)
    modal run tools/modal_app.py::smoke | ::fetch_base | ::evaluate --stage T2_gate --run-id R | ::upload --src-dir ... --repo ... --confirm yes
A dying client stops the app = the container is killed (the current kill semantic). Preemption: Modal restarts the same input; run_stage is
idempotent: DONE marker -> skip, else resume from the newest VERIFIED full state (rolling full state, halo callbacks/full_state_checkpoint.py),
else restart the stage. A non-zero training exit is RETURNED (the local entrypoint exits with it), never raised, so Modal's retries only fire on
preemption/infrastructure failure. The 24 h per-attempt limit is Modal's `timeout`; money is capped locally.
"""
import hashlib, shutil, importlib.util, json, os, shlex, signal, subprocess, sys, threading, time, types

import modal  # tests put a stub module in sys.modules first

HOME = "/root"                                                     # Modal containers run as root: expanduser("~") == /root, so no source edits
CRATER = f"{HOME}/Agent/career/workspace/crater"             # the hard-coded path crater15/* use
VOL = "/mnt/crater"                                               # Volume v2 mount: checkpoints, logs, datasets, weights, hf cache
HALO = "/workspace"                                               # Halo checkout inside the trainer image
LOCAL_CRATER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LOCAL_HALO = os.environ.get("HALO_DIR") or os.path.normpath(os.path.join(LOCAL_CRATER, "..", "halo-private"))
if not os.path.isdir(LOCAL_HALO):   # public layout: Halo (with our overlay) is the repo root next to crater-live/
    LOCAL_HALO = os.path.normpath(os.path.join(LOCAL_CRATER, ".."))
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"   # PR #447 recipe
VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"
VOLUME_NAME = "crater"
SECRET_NAME = os.environ.get("CRATER_MODAL_SECRET", "hf-token")   # secret by NAME only default hf-token; the author creates it with an HF_TOKEN key)
BASE_REPO = "mistralai/Ministral-3-3B-Base-2512"                  # = model_name_or_path of T2_sft.yaml
BASE_REV = "6f9c4b12a95b139af68670a6713616b757923735"   # = model_revision of T2_sft.yaml, rented_eval MODEL_REV (preflight checks all)
PRIV_NAME, PRIV = "crater-private-items", "/mnt/crater-private"       # PRIVATE Volume with the GPQA-derived transfer items (the author uploads them with `modal volume put`; NEVER in the image, git or HF); mounted ONLY in eval_fn
SESSION1 = dict(stages="S0,S1,S2,S3", budgets="S0=6,S1=5,S2=15,S3=30", max_usd=5.0, max_minutes=62.0, timeout_s=85 * 60, upload_proof_min=15.0)   # + UPLOAD PROOF after S3 (<= 15 min, ~1.2 USD): local cap 6.5 USD / 80 min, NEEDS the author's go   # first Modal session, 1 GPU
TIMEOUT_S = 24 * 3600                                              # Modal per-attempt maximum (only functions without a stage cap below)
# spend protection INSIDE Modal. (1) per-function Modal `timeout` = the largest stage cap that function runs + 0.2 h; (2) in-container cap per STAGE (hours, cumulative over retries via LEDGER.json in the stage dir):
# the stage process group is killed when the stage's cumulative container time reaches the cap (rc 6). Mirrors W/AUTHORISED max_hours of results/evening_plan.md. Emergency path: `modal app stop <ap-id>` (id is in the stage log / modal.com/apps).
STAGE_CAP_H = {"T5_selfplay_p2": 4.7, "T2p_b_sft": 0.6, "T2p_b_gate": 0.15, "T2p_sft": 0.6, "T2p_gate": 0.25, "T2_sft": 3.2, "T2_gate": 0.5, "T4_selfplay": 12.5, "T2_eval_s1": 2.0, "T2_eval_s2": 1.0, "T4_eval_s1": 2.0, "T4_eval_s2": 1.0, "T2_qa_calib": 1.0, "BASE_eval_transfer": 1.0, "T2_curve_s25": 0.45, "T2_curve_s50": 0.45, "T2_curve_s100": 0.45, "T2_curve_s150": 0.45, "A1_condensed_sft": 0.8, "A2_moveonly_sft": 0.8, "A1_eval": 0.45, "A2_eval": 0.45, "T2_step25_line": 0.6, "T4f1_u50_eval": 0.6, "T4f1_u80_eval": 0.6, "T2_eval_s3": 0.6, "T4_eval_s3": 0.6, "BASE_eval_transfer_s3": 0.6, "T2_step25_s3": 0.6, "T2c25_vs_teacher": 0.5, "T2_vs_teacher": 0.5, "T4_vs_teacher": 0.5, **{f"{k}_gs_s{n}": 0.4 for k in ("T2", "T4", "T2c25") for n in ("17", "18")}, "T4b_selfplay_base": 6.0, "T4c_selfplay_hp": 2.1, "T4c60_selfplay_hp": 2.1, "T4c_smoke_hp": 0.5, "T4b_gate_u10": 0.4, "T4b_gate_u20": 0.4, "T4b_gate_u30": 0.4, "T4b_gate_u40": 0.4, "T4b_gate_u50": 0.4, "T4b_eval": 0.6, **{f"T4f1_tr_u{u}": 0.4 for u in (20, 40, 60, 80)}, **{f"T4b_tr_u{u}": 0.4 for u in (10, 20, 30, 40)}, **{f"T2_tr_s{n}": 0.4 for n in (75, 125, 175, 200)}}
def _t(h): return int(h * 3600)
T_1GPU, T_2GPU, T_GATE, T_EVAL, T_CPU = _t(3.4), _t(12.7), _t(0.7), _t(2.2), _t(1.2)
GPU_1, GPU_2 = "H100", "H100:2"                                   # "H100!" pins H100 (VERIFIED also with a count, "H100!:2"); env CRATER_MODAL_GPU_PIN=1 adds "!" to GPU_1
RATE_USD_PER_GPU_H = 4.75                                          # 4.29 Modal H100 + CPU/memory share the rescaler default
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), f"{CRATER}/tools"]   # minilineage.py (stdlib) sits next to this file locally and in the baked image (Modal imports this module by name)
import minilineage as ML                                           #
try: from profiling import ctl as PROF                               # container-level sampler (CRATER_PROFILE=0 disables); never blocks a run
except Exception: PROF = None
MINI = ML.MINI                                                     # mini lineage T2 -> gate -> T4 + slice + proof): caps in minilineage.MINI

# --- stage table: mirrors results/configs/lineage_queue.yaml (names, parents, templates) with Modal paths --------------------------------
Q = f"{CRATER}/results/crater_q_dataset_v2"
STAGES = {
    "T2_sft": dict(kind="sft", gpus=1, tpl="T2_sft.yaml", parent=None, data=[f"{CRATER}/results/crater15_dataset/sft_n1_273.jsonl"], resumable=False),
    "T4_selfplay": dict(kind="rl", gpus=2, tpl="T4_selfplay.yaml", parent="T2_sft", data=[], resumable=True),
    "T6_question": dict(kind="rl", gpus=2, tpl="question_stage_T6.yaml", parent="T2_sft", data=[f"{Q}/train.jsonl", f"{Q}/heldout.jsonl"], resumable=True),
    "T8_selfplay": dict(kind="rl", gpus=2, tpl="T8_selfplay.yaml", parent="T6_question", data=[], resumable=True),
    "T2_gate": dict(kind="gate", gpus=1, of="T2_sft", tag="T2g"),
    "T6_gate": dict(kind="gate", gpus=1, of="T6_question", tag="T6g"),
}
# EVALUATION stages (separate queue results/configs/lineage_queue_eval_modal.yaml, run by a SECOND local runner: a failing eval can never stop the training chain).
# previous-stage opponent (as lineage_queue.yaml): T2 vs base, T4 vs T2, T6 vs T2, T8 vs T6. s1 = games vs bot:naive:12 (240) + vs previous stage + transfer seed 20261217; s2 = transfer seed 20261218; teacher = PAID API, manual.
for _m, _of, _prev in (("T2", "T2_sft", "base"), ("T4", "T4_selfplay", "T2_sft")):   # question branch dropped: no T6/T8 evaluation stages (their STAGES entries above stay on disk, unused)
    STAGES[f"{_m}_eval_s1"] = dict(kind="eval", gpus=1, of=_of, prev=_prev, tag=f"{_m}f-s20261217", seed=20261217, phases="s1")
    STAGES[f"{_m}_eval_s2"] = dict(kind="eval", gpus=1, of=_of, prev=_prev, tag=f"{_m}f-s20261218", seed=20261218, phases="s2")
    STAGES[f"{_m}_game_score_teacher"] = dict(kind="eval", gpus=1, of=_of, prev=_prev, tag=f"{_m}f-teacher", seed=None, phases="teacher", manual=True)
for _n in (25, 50, 100, 150):   # MEASUREMENT ONLY: the existing T2 curve checkpoints (games N=40 + transfer once, seed 20261217), no gate verdict (a low valid share must not stop the measurement)
    STAGES[f"T2_curve_s{_n}"] = dict(kind="eval", gpus=1, of="T2_sft", prev=None, tag=f"T2c{_n}", seed=20261217, phases="curve", step=_n)
for _a, _fn in (("A1_condensed", "sft_n1_273_condensed_final.jsonl"), ("A2_moveonly", "sft_n1_273_moveonly.jsonl")):   # ABLATION ARMS of the teacher SFT (same recipe as T2_sft, only the data file differs), own 1-GPU containers, LEAN evaluation
    STAGES[f"{_a}_sft"] = dict(kind="sft", gpus=1, tpl=f"{_a}_sft.yaml", parent=None, data=[f"{CRATER}/results/crater15_dataset/{_fn}"], resumable=False)
    STAGES[f"{_a[:2]}_eval"] = dict(kind="eval", gpus=1, of=f"{_a}_sft", prev=None, tag=f"{_a[:2]}f", seed=20261217, phases="abl")
STAGES["T2_step25_line"] = dict(kind="eval", gpus=1, of="T2_sft", prev=None, tag="T2c25p", seed=20261218, phases="pl", step=25)   # parent-line rows of the T4 parent (T2 step 25): 240 games vs bot:naive:12 + transfer seed 20261218
STAGES["T4b_selfplay_base"] = dict(kind="rl", gpus=2, tpl="T4b_selfplay_base.yaml", parent="T2_sft", data=[], resumable=True)   # pure self-play from the BASE (parent weights = PARENT_CKPT = the pinned base snapshot on the Volume; "T2_sft" only fills the unused parent-dir argument)
for _u in (10, 20, 30, 40, 50):   # curve: the 40-game validity gate from the weights-only checkpoint of update _u (step 2*_u), no parent needed (the stage may still be training)
    STAGES[f"T4b_gate_u{_u}"] = dict(kind="eval", gpus=1, of=None, prev=None, tag=f"T4bg{_u}", seed=None, phases="gl", step=2 * _u, src="T4b_selfplay_base")
STAGES["T4b_eval"] = dict(kind="eval", gpus=1, of="T4b_selfplay_base", prev=None, tag="T4bf", seed=20261217, phases="abl")   # lean set at the end: 40-game validity + 240 games vs bot + transfer once
for _u, _st in ((50, 100), (80, 160)):   # lean set on the T4 (fresh, T2-step-25 parent) weights-only checkpoints while T4 trains (update 75 is not a save point: checkpoints every 20 steps = 10 updates; nearest above = update 80)
    STAGES[f"T4f1_u{_u}_eval"] = dict(kind="eval", gpus=1, of=None, prev=None, tag=f"T4fu{_u}", seed=20261217, phases="abl", step=_st, src="T4_selfplay")
for _m, _of, _prev in (("T2", "T2_sft", "base"), ("T4", "T4_selfplay", "T2_sft")):   # THIRD transfer seed 20261219 (optional queue W_S3, after the T4 final evals)
    STAGES[f"{_m}_eval_s3"] = dict(kind="eval", gpus=1, of=_of, prev=_prev, tag=f"{_m}f-s20261219", seed=20261219, phases="s2")
STAGES["BASE_eval_transfer_s3"] = dict(kind="eval", gpus=1, of=None, prev=None, tag="BASEf-s20261219", seed=20261219, phases="base")
STAGES["T2_step25_s3"] = dict(kind="eval", gpus=1, of="T2_sft", prev=None, tag="T2c25-s20261219", seed=20261219, phases="tr", step=25)
for _k, _of, _step in (("T2", "T2_sft", None), ("T4", "T4_selfplay", None), ("T2c25", "T2_sft", 25)):   # 2 extra 240-game vs bot:naive:12 runs with other SAMPLING seeds (game_score.py --sampling-seed, noise-band seeds 20261217/20261218); the existing 240-game run = seed 0
    for _gs in (20261217, 20261218):
        STAGES[f"{_k}_gs_s{str(_gs)[-2:]}"] = dict(kind="eval", gpus=1, of=_of, prev=None, tag=f"{_k}gs{str(_gs)[-2:]}", seed=None, gs_seed=_gs, phases="gs", step=_step)
for _k, _of, _step in (("T2c25", "T2_sft", 25), ("T2", "T2_sft", None), ("T4", "T4_selfplay", None)):   # 120 games vs the TEACHER (Mistral Small 4 API, reasoning off), API cap 4 USD total (1.3 per model), needs the Modal secret named in CRATER_MODAL_API_SECRET (env MISTRAL_API_KEY inside)
    STAGES[f"{_k}_vs_teacher"] = dict(kind="eval", gpus=1, of=_of, prev=None, tag=f"{_k}vt", seed=None, phases="vt", step=_step, api=True)
STAGES["BASE_eval_transfer"] = dict(kind="eval", gpus=1, of=None, prev=None, tag="BASEf-s20261217", seed=20261217, phases="base")   # the BASE model's transfer set once, same path/image/script/seed as T2_eval_s1 (private items volume), weights = the base copy on the Volume
for _u in (20, 40, 60, 80):   # TRANSFER CURVE (optional queue W_CURVE_T, seed 20261217, transfer only; lenient scoring on privatehost): T4 fresh run updates 20..80 = checkpoint-40/80/120/160
    STAGES[f"T4f1_tr_u{_u}"] = dict(kind="eval", gpus=1, of=None, prev=None, tag=f"T4ftr{_u}", seed=20261217, phases="tr", step=2 * _u, src="T4_selfplay")
for _u in (10, 20, 30, 40):   # T4b updates 10..40 = checkpoint-20/40/60/80 (as they appear)
    STAGES[f"T4b_tr_u{_u}"] = dict(kind="eval", gpus=1, of=None, prev=None, tag=f"T4btr{_u}", seed=20261217, phases="tr", step=2 * _u, src="T4b_selfplay_base")
for _n in (75, 125, 175, 200):   # LAST, only if headroom allows: T2 curve points not yet measured (weights-only checkpoints exist: T2 saved 25,50,...,200 + final 207)
    STAGES[f"T2_tr_s{_n}"] = dict(kind="eval", gpus=1, of="T2_sft", prev=None, tag=f"T2tr{_n}", seed=20261217, phases="tr", step=_n)
STAGES["T4c_selfplay_hp"] = dict(kind="rl", gpus=2, tpl="T4c_selfplay_hp.yaml", parent="T2_sft", data=[], resumable=True)   # HP-shaped self-play from T2 STEP 25 (PARENT_CKPT), run_seed = T4_selfplay_f1's; first 20 updates under a 20 USD cap (STAGE_CAP_H 2.1 h), stop after update 20 unless released
STAGES["T5_selfplay_p2"] = dict(kind="rl", gpus=2, tpl="T5_selfplay_p2.yaml", parent="T2_sft", data=[], resumable=True)   # T5: P2b/lock-v3 self-play from T2p_b step 25 (PARENT_CKPT), 50 updates, cap 45 USD (4.7 h)
STAGES["T4c60_selfplay_hp"] = dict(kind="rl", gpus=2, tpl="T4c60_selfplay_hp.yaml", parent="T2_sft", data=[], resumable=True)   # option: HP-shaped self-play from T4 f1 update 60 (checkpoint-120), seed 20261222, 20 updates, cap 2.1 h
STAGES["T4c_smoke_hp"] = dict(kind="rl", gpus=2, tpl="T4c_smoke_hp.yaml", parent="T2_sft", data=[], resumable=False)         # 1-update real-container smoke of the T4c env/image (paid, ~3 USD)
STAGES["T2_qa_calib"] = dict(kind="eval", gpus=1, of="T2_sft", prev=None, tag="T2qa", seed=None, phases="qa", optional=True)    # QA calibration of the T2 weights (measurement; optional)
RENTED_ENV = {"CRATER_DIR": CRATER, "VLLM_CMD": "vllm-serve", "CLIENT_PY": "python3", "HF_CLI": "hf", "FRESH_ON_GATE_FAIL": "1", "CUDA_VISIBLE_DEVICES": "0", "KILL_SERVER_ON_EXIT": "1"}   # the container layout rented_eval.sh needs (PR 447 wrapper = vllm serve)
TEACHER_MAX_USD = 5
TEACHER_VS_MAX_USD = 1.3   # per model; 3 models = 3.9 <= the 4 USD total cap


STAGE_DIR_ALIAS = {"T5_selfplay_p2": "T5_p2", "T4_selfplay": "T4_selfplay_f1", "T4c_selfplay_hp": "T4c_hp_a3", "T4c60_selfplay_hp": "T4c60_hp"}   # DECIDED 2026-12-12 (DECISIONS.md): fresh T4 from T2 step 25; a FRESH T4 gets a new stage dir (the 12 old updates stay in W/stages/T4_selfplay): {"T4_selfplay": "T4_selfplay_f1"} (set at the parent decision; pull with the alias name)
STAGES["T2p_sft"] = dict(kind="sft", gpus=1, tpl="T2p_sft.yaml", parent=None, data=[f"{CRATER}/results/p2_locked_dataset/sft_locked.jsonl"], resumable=False)   # T2p: T2 recipe, 25 steps, lock v3 data
STAGES["T2p_gate"] = dict(kind="gate", gpus=1, of="T2p_sft", tag="T2pg", t2p=True)   # 40 games self-play, lock v3, valid share >= 0.80
STAGES["T2p_b_sft"] = dict(kind="sft", gpus=1, tpl="T2p_b_sft.yaml", parent=None, data=[f"{CRATER}/results/p2_locked_dataset/sft_locked_short150.jsonl"], resumable=False)   # shortest 150 rows, from BASE
STAGES["T2p_b_gate"] = dict(kind="gate", gpus=1, of="T2p_b_sft", tag="T2pbg", t2p=True)
PARENT_CKPT = {"T5_selfplay_p2": "/mnt/crater/W/stages/T2p_b_sft/ckpt/checkpoint-25", "T4c60_selfplay_hp": "/mnt/crater/W/stages/T4_selfplay_f1/ckpt/checkpoint-120", "T4c_selfplay_hp": "/mnt/crater/W/stages/T2_sft/ckpt/checkpoint-25", "T4c_smoke_hp": "/mnt/crater/W/stages/T2_sft/ckpt/checkpoint-25", "T4b_selfplay_base": "/mnt/crater/base", "T4_selfplay": "/mnt/crater/W/stages/T2_sft/ckpt/checkpoint-25"}   # DECIDED: T2 step 25; stage -> absolute checkpoint dir used as parent weights instead of the latest checkpoint of the parent stage dir
def stage_dir(stage, vol=VOL): return f"{vol}/W/stages/{STAGE_DIR_ALIAS.get(stage, stage)}"
def ckpt_dir(stage, vol=VOL): return f"{stage_dir(stage, vol)}/ckpt"
def done_file(stage, vol=VOL): return f"{stage_dir(stage, vol)}/DONE"


def stage_command(stage, vol=VOL, resume_from=None):
    """(argv string, env dict) for the in-container stage: the REAL launcher tools/train_stage.sh, or rented_eval.sh for a gate."""
    s = STAGES[stage]; sd = stage_dir(stage, vol); eval_env = dict(RENTED_ENV, EVAL_OUT=f"{sd}/results", CRATER_EVAL_ROOT=f"{sd}/eval")
    base = f"bash {CRATER}/tools/rented_eval.sh --no-setup --root {sd}/eval --base-weights {vol}/base --hf-cache {vol}/hf"
    if s["kind"] == "gate" and s.get("t2p"):   # T2p gate: tools/t2p_gate.py on the served final checkpoint; server stopped explicitly
        w = f"$(cat {stage_dir(s['of'], vol)}/FINAL_PATH)"; out = f"{sd}/results/crater15_eval_runs/{s['tag']}-light"
        return (f"{base} --weights {w} --tag {s['tag']} --force check_format serve && python3 -I {CRATER}/tools/t2p_gate.py run --url http://127.0.0.1:8000 --model crater-model --out {out}; RC=$?; "
                f"{base} --weights {w} --tag {s['tag']} --force stop-server; exit $RC"), dict(eval_env, KILL_SERVER_ON_EXIT="0")
    if s["kind"] == "gate":   # the REAL gate (rented_eval.sh gate stage, N=40, two-stage, real thresholds); the mini lineage runs the SAME script with fewer games/rounds
        w = f"$(cat {stage_dir(s['of'], vol)}/FINAL_PATH)"
        return f"{base} --weights {w} --tag {s['tag']} --light 40 --two-stage check_format serve games gate stop-server", eval_env
    if s["kind"] == "eval" and s["phases"] == "qa":   # serve the T2 weights with rented_eval.sh, run tools/qa_calibration.py on the live server (K=15 x 10 answers x 16 groups), stop the server
        w = f"$(cat {stage_dir(s['of'], vol)}/FINAL_PATH)"
        return (f"bash {CRATER}/tools/qa_calibration_stage.sh --weights {w} --root {sd}/eval --out {sd}/results/qa --k 15 --n 10 -- --no-setup --base-weights {vol}/base --hf-cache {vol}/hf"), eval_env
    if s["kind"] == "eval" and s["phases"] == "abl":   # lean eval: 40-game validity info (soft, no gate verdict) + 240 games vs bot:naive:12 + transfer ONCE (seed 20261217); no second seed, no previous-stage games
        w = f"{stage_dir(s['src'], vol)}/ckpt/checkpoint-{s['step']}" if s.get("src") else f"$(cat {stage_dir(s['of'], vol)}/FINAL_PATH)"
        return (f"{base} --weights {w} --tag {s['tag']}v --private-items {PRIV} --force --light 40 check_format serve games stop-server && sleep 20 && "
                f"{base} --weights {w} --tag {s['tag']} --private-items {PRIV} --force --seed {s['seed']} check_format serve game_score_bot transfer stop-server"), eval_env
    if s["kind"] == "eval" and s["phases"] == "gl":
        w = f"{stage_dir(s['src'], vol)}/ckpt/checkpoint-{s['step']}"
        return f"{base} --weights {w} --tag {s['tag']} --force --light 40 check_format serve games stop-server", eval_env
    if s["kind"] == "eval" and s["phases"] == "vt":
        w = f"{stage_dir(s['of'], vol)}/ckpt/checkpoint-{s['step']}" if s.get("step") else f"$(cat {stage_dir(s['of'], vol)}/FINAL_PATH)"
        return f"{base} --weights {w} --tag {s['tag']} --force --yes-api --max-usd {TEACHER_VS_MAX_USD} --games-per-type 15 --game-concurrency 8 check_format serve game_score_teacher stop-server", eval_env
    if s["kind"] == "eval" and s["phases"] == "gs":
        w = f"{stage_dir(s['of'], vol)}/ckpt/checkpoint-{s['step']}" if s.get("step") else f"$(cat {stage_dir(s['of'], vol)}/FINAL_PATH)"
        return f"{base} --weights {w} --tag {s['tag']} --force --game-sampling-seed {s['gs_seed']} check_format serve game_score_bot stop-server", eval_env
    if s["kind"] == "eval" and s["phases"] == "tr":
        w = f"{stage_dir(s['src'] if s.get('src') else s['of'], vol)}/ckpt/checkpoint-{s['step']}"   # src = a stage still training (weights-only checkpoint), of = a finished one
        return f"{base} --weights {w} --tag {s['tag']} --private-items {PRIV} --force --seed {s['seed']} check_format serve transfer stop-server", eval_env
    if s["kind"] == "eval" and s["phases"] == "pl":
        w = f"{stage_dir(s['of'], vol)}/ckpt/checkpoint-{s['step']}"
        return f"{base} --weights {w} --tag {s['tag']} --private-items {PRIV} --force --seed {s['seed']} check_format serve game_score_bot transfer stop-server", eval_env
    if s["kind"] == "eval" and s["phases"] == "curve":   # one server, games (light 40 maps) then transfer, no gate stage
        w = f"{stage_dir(s['of'], vol)}/ckpt/checkpoint-{s['step']}"
        return f"{base} --weights {w} --tag {s['tag']} --private-items {PRIV} --force --light 40 --seed {s['seed']} check_format serve games transfer stop-server", eval_env
    if s["kind"] == "eval":
        w = f"$(cat {stage_dir(s['of'], vol)}/FINAL_PATH)" if s.get("of") else f"{vol}/base"; pw = f"{vol}/base" if s["prev"] in ("base", None) else f"$(cat {stage_dir(s['prev'], vol)}/FINAL_PATH)"
        common = f"{base} --weights {w} --tag {s['tag']} --private-items {PRIV}"
        if s["phases"] == "s1":   # SEQUENTIAL phases (simplest reliable): A = server on the model alone (0.90): games vs bot + transfer; B = the model and the previous stage as TWO servers (0.42 each): games vs previous
            cmd = (f"{common} --force --seed {s['seed']} check_format serve game_score_bot transfer stop-server && sleep 20 && "     # --force: a first run wrote its done-files while the game_score output path was wrong (rented_eval.sh gs_run, fixed): redo, finished games are skipped by the harness itself
                   f"{common} --force --prev-weights {pw} check_format serve game_score_prev stop-server")
        elif s["phases"] in ("s2", "base"): cmd = f"{common} --seed {s['seed']} check_format serve transfer stop-server"
        else: cmd = f"{common} --yes-api --max-usd {TEACHER_MAX_USD} check_format serve game_score_teacher stop-server"
        return cmd, eval_env
    parent = f"{stage_dir(s['parent'], vol)}" if s["parent"] else "-"
    cmd = f"bash {CRATER}/tools/train_stage.sh {s['kind']} {stage} {CRATER}/results/configs/{s['tpl']} {stage_dir(stage, vol)} {parent} " + " ".join(s["data"])
    env = {"HALO_DIR": HALO, "VLLM_CMD": "vllm-serve", "CUDA_VISIBLE_DEVICES": "0,1" if s["gpus"] == 2 else "0"}
    if resume_from: env["RESUME_FROM"] = resume_from
    if stage in PARENT_CKPT: env["PARENT_CKPT"] = PARENT_CKPT[stage]
    return cmd.strip(), env


def verify_outputs(stage, vol=VOL):
    """-> (ok, why). An exit 0 is not enough (a STOP file or an old done-file also exits 0): the gate verdict file must say PASS, an eval stage must have its summaries on the Volume."""
    s = STAGES[stage]; R = f"{stage_dir(stage, vol)}/results"
    def j(p):
        try: return json.load(open(p))
        except (OSError, ValueError): return None
    if s["kind"] == "gate":
        v = j(f"{R}/crater15_eval_runs/{s['tag']}-light/gate_verdict.json"); return (v or {}).get("verdict") == "PASS", f"gate verdict {(v or {}).get('verdict')} ({R}/crater15_eval_runs/{s['tag']}-light/gate_verdict.json)"
    if s["kind"] != "eval": return True, ""
    need = {"s1": [f"{R}/game_score/{s['tag']}-vs-bot/summary.json", f"{R}/game_score/{s['tag']}-vs-prev/summary.json"], "gl": [f"{R}/crater15_eval_runs/{s['tag']}-light/report.json"], "pl": [f"{R}/game_score/{s['tag']}-vs-bot/summary.json"], "abl": [f"{R}/game_score/{s['tag']}-vs-bot/summary.json", f"{R}/crater15_eval_runs/{s['tag']}v-light/report.json"], "teacher": [f"{R}/game_score/{s['tag']}-vs-teacher/summary.json"], "s2": [], "tr": [], "vt": [f"{R}/game_score/{s['tag']}-vs-teacher/summary.json"], "gs": [f"{R}/game_score/{s['tag']}-vs-bot/summary.json"], "base": [], "curve": [f"{R}/crater15_eval_runs/{s['tag']}-light/report.json"], "qa": [f"{R}/qa/calibration_report.json"]}[s["phases"]]
    miss = [p for p in need if not os.path.exists(p)]
    if s["phases"] in ("s1", "s2", "base", "curve", "abl", "pl", "tr"):
        t = j(f"{R}/crater15_base_eval/transfer/{s['tag']}/report.json")
        if not t or not t.get("complete"): miss.append(f"{R}/crater15_base_eval/transfer/{s['tag']}/report.json (complete)")
    return not miss, ("missing: " + ", ".join(miss)) if miss else ""


def write_sha256sums(stage, vol=VOL):
    """results written to the Volume stage dir with sha256 (SHA256SUMS next to results/)."""
    sd = stage_dir(stage, vol); R = f"{sd}/results"; lines = []
    for r, _, fs in os.walk(R):
        for f in sorted(fs): p = os.path.join(r, f); h = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.getsize(p) < 200_000_000 else "SKIPPED-BIG"; lines.append(f"{h}  {os.path.relpath(p, sd)}")
    open(f"{sd}/SHA256SUMS", "w").write("\n".join(sorted(lines)) + "\n"); return len(lines)


def missing_parents(stage, vol=VOL):
    s = STAGES[stage]; need = ([s["of"]] if s.get("of") else []) + ([s["prev"]] if s.get("prev") not in (None, "base") else [])
    return [n for n in need if not os.path.exists(done_file(n, vol))]


def cmd_hash(stage, vol=VOL): return hashlib.sha256(stage_command(stage, vol)[0].encode()).hexdigest()[:16]


def load_rolling(halo_dir=HALO):
    """halo.callbacks.full_state_checkpoint by path (works with or without torch/transformers installed)."""
    try: import transformers  # noqa: F401
    except ImportError:
        stub = types.ModuleType("transformers"); stub.TrainerCallback = type("TrainerCallback", (), {}); sys.modules["transformers"] = stub
    sp = importlib.util.spec_from_file_location("full_state_checkpoint", os.path.join(halo_dir, "halo", "callbacks", "full_state_checkpoint.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def decide_resume(stage, vol=VOL, halo_dir=HALO):
    """-> ('done', final_path) | ('refuse', why) | ('resume', ckpt) | ('restart', discarded_dir_or_None) | ('fresh', None)."""
    df = done_file(stage, vol)
    if os.path.exists(df):
        rec = json.load(open(df))
        if rec.get("cmd_hash") != cmd_hash(stage, vol): return "refuse", "DONE exists but the stage command changed (queue exit 5 semantic): remove DONE deliberately"
        return "done", rec.get("final")
    ck = ckpt_dir(stage, vol)
    if not os.path.isdir(ck) or not os.listdir(ck): return "fresh", None
    if STAGES[stage].get("resumable"):
        latest = load_rolling(halo_dir).latest_verified_full_state(ck)
        if latest: return "resume", latest
    return "restart", ck   # weights-only checkpoints cannot resume exactly: the stage restarts, leftovers are moved aside


class Committer(threading.Thread):
    """volume.commit() as soon as the checkpoint tree changed (polled) and at least every `max_idle` seconds; a final commit on stop()."""
    def __init__(self, volume, watch, poll=10.0, max_idle=60.0):
        super().__init__(daemon=True); self.volume, self.watch, self.poll, self.max_idle = volume, watch, poll, max_idle
        self.stop_ev = threading.Event(); self.commits = 0; self._last = None; self._t = time.time()

    def signature(self):
        sig = []
        for r, _, fs in os.walk(self.watch):
            for f in fs:
                try: st = os.stat(os.path.join(r, f)); sig.append((os.path.join(r, f), st.st_size, int(st.st_mtime)))
                except OSError: pass
        return hash(tuple(sorted(sig)))

    def commit(self):
        try: self.volume.commit(); self.commits += 1
        except Exception as e: print("volume.commit failed:", e, flush=True)   # never kill training for it

    def run(self):
        while not self.stop_ev.wait(self.poll):
            sig = self.signature()
            if sig != self._last or time.time() - self._t >= self.max_idle: self._last = sig; self._t = time.time(); self.commit()

    def stop(self): self.stop_ev.set(); self.commit()


def prov_event(stage, vol, *kv, run=subprocess.run):
    """ container-side provenance events (attempt / container_sigterm / container_exit) next to the ones train_stage.sh writes; never raises."""
    try: run(["python3", f"{CRATER}/tools/provenance.py", "event", stage_dir(stage, vol), *kv], capture_output=True, text=True, timeout=60)
    except Exception as e: print("provenance event skipped:", e, flush=True)


def audit_stage(stage, vol, run=subprocess.run):
    """tools/log_audit.py RUN --expect-final at every train-stage exit of the Modal path (output -> provenance/log_audit_container.txt, committed with the stage dir); never raises, never changes rc."""
    if STAGES[stage]["kind"] not in ("sft", "rl"): return None
    try:
        r = run(["python3", f"{CRATER}/tools/log_audit.py", stage_dir(stage, vol), "--expect-final"], capture_output=True, text=True, timeout=600)
        os.makedirs(f"{stage_dir(stage, vol)}/provenance", exist_ok=True); open(f"{stage_dir(stage, vol)}/provenance/log_audit_container.txt", "w").write(f"rc={r.returncode}\n{(r.stdout or '')[-6000:]}{(r.stderr or '')[-1500:]}")
        return r.returncode
    except Exception as e: print("log_audit skipped:", e, flush=True); return None


def execute_stage(stage, run_id, volume, vol=VOL, halo_dir=HALO, popen=subprocess.Popen, poll=10.0, install_signals=True, now=time.time):
    """The container body. Returns a dict (rc 0 = DONE written). Never raises on a failing command."""
    try: volume.reload()                      # other containers' commits (parent weights); fails 'volume busy' only with open files
    except Exception as e: print("volume.reload:", e, flush=True)
    if STAGES[stage]["kind"] in ("gate", "eval"):
        miss = missing_parents(stage, vol)
        if miss: return dict(stage=stage, rc=4, decision="parents", error=f"parent stage(s) not DONE on the Volume: {miss}")
    try:   # REAL free space of the Volume mount (statvfs), logged at stage start. NEVER blocks (Modal Volumes may report a nominal number); only an absurdly low value (< 20 GB) stops
        sv = os.statvfs(vol); free_gb = sv.f_bavail * sv.f_frsize / 1e9; tot_gb = sv.f_blocks * sv.f_frsize / 1e9
        print(f"[run_stage] {stage} volume statvfs: free {free_gb:.0f} GB of {tot_gb:.0f} GB (Modal may report a nominal size; T4 needs ~77 GB weights + ~46 GB full state)", flush=True)
        if free_gb < 20: return dict(stage=stage, rc=5, decision="refuse", error=f"volume free {free_gb:.0f} GB < 20 GB: not starting (nothing deleted; the author decides)")
    except OSError as e: print("statvfs:", e, flush=True)
    what, arg = decide_resume(stage, vol, halo_dir)
    print(f"[run_stage] {stage} run_id={run_id} decision={what} {arg}", flush=True)
    if what == "done": return dict(stage=stage, rc=0, decision=what, final=arg)
    if what == "refuse": return dict(stage=stage, rc=5, decision=what, error=arg)
    if what == "restart":
        os.rename(arg, f"{arg}.discarded-{int(now())}")
    os.makedirs(stage_dir(stage, vol), exist_ok=True)
    cmd, env = stage_command(stage, vol, resume_from=arg if what == "resume" else None)
    full_env = dict(os.environ, **env)
    log = open(f"{stage_dir(stage, vol)}/stage.log", "a")
    log.write(f"\n=== attempt at {time.strftime('%FT%TZ', time.gmtime(now()))} decision={what} resume_from={arg if what == 'resume' else None} run_id={run_id}\n"); log.flush()
    prov_event(stage, vol, "attempt", f"decision={what}", f"resume_from={arg if what == 'resume' else None}", f"run_id={run_id}")
    try: _used = float(json.load(open(f"{stage_dir(stage, vol)}/LEDGER.json")).get("seconds", 0.0))
    except (OSError, ValueError): _used = 0.0
    if STAGE_CAP_H.get(stage) and _used >= STAGE_CAP_H[stage] * 3600 - 60: return dict(stage=stage, rc=6, decision="refuse", error=f"max_hours {STAGE_CAP_H[stage]} h already used ({_used / 3600:.2f} h): not starting (nothing deleted)")
    committer = Committer(volume, stage_dir(stage, vol), poll=poll); committer.start()
    p = popen(["bash", "-c", cmd], stdout=log, stderr=subprocess.STDOUT, env=full_env, start_new_session=True)
    if install_signals:   # preemption: SIGTERM, short grace. Pass it on to the child group, commit, leave (Modal then restarts the input)
        def on_term(signum, frame):
            try: os.killpg(p.pid, signal.SIGTERM)
            except OSError: pass
            prov_event(stage, vol, "container_sigterm", f"signum={signum}"); committer.stop(); sys.exit(128 + signum)
        signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)
    cap_s = STAGE_CAP_H.get(stage, 0) * 3600; led = f"{stage_dir(stage, vol)}/LEDGER.json"; done_ev = threading.Event(); hit = []
    def _wd():   # cumulative in-container cap (ledger survives retries/restarts); also keeps LEDGER.json current for a preempted attempt
        t0w = time.time()
        while not done_ev.wait(30.0 if cap_s else 3600):
            used = spent0 + time.time() - t0w
            try: json.dump({"stage": stage, "seconds": round(used, 1), "cap_s": cap_s, "utc": time.strftime("%FT%TZ", time.gmtime())}, open(led, "w"))
            except OSError: pass
            if cap_s and used >= cap_s and not hit:
                hit.append(used); prov_event(stage, vol, "max_hours_cap", f"used_s={used:.0f}", f"cap_s={cap_s:.0f}")
                for sig_ in (signal.SIGTERM, signal.SIGKILL):
                    try: os.killpg(p.pid, sig_)
                    except (OSError, ProcessLookupError): pass
                    if done_ev.wait(30.0): break
    try: spent0 = float(json.load(open(led)).get("seconds", 0.0))
    except (OSError, ValueError): spent0 = 0.0
    threading.Thread(target=_wd, daemon=True).start()
    try: rc = p.wait()
    finally: done_ev.set(); committer.stop()
    if hit: rc = 6
    prov_event(stage, vol, "container_exit", f"rc={rc}"); audit_stage(stage, vol); committer.commit()
    out = dict(stage=stage, rc=rc, decision=what, resume_from=arg if what == "resume" else None, commits=committer.commits)
    if rc == 0 and STAGES[stage]["kind"] in ("gate", "eval"):
        ok, why = verify_outputs(stage, vol)
        if not ok: rc = out["rc"] = 1; out["error"] = "exit 0 but outputs not valid: " + why
        elif STAGES[stage]["kind"] == "eval": write_sha256sums(stage, vol)
    if rc == 0:
        final = None
        fp = f"{stage_dir(stage, vol)}/FINAL_PATH"
        if os.path.exists(fp): final = open(fp).read().strip()
        tmp = done_file(stage, vol) + ".tmp"
        json.dump({"cmd_hash": cmd_hash(stage, vol), "final": final, "run_id": run_id, "utc": time.strftime("%FT%TZ", time.gmtime(now()))}, open(tmp, "w")); os.replace(tmp, done_file(stage, vol))
        out["final"] = final; committer.commit()
    return out


def upload_gate(src_dir, repo, confirm, scrub_cmd=None, run=subprocess.run):
    """scrub_for_public.py first (GPQA transfer_v3 items, tokens, emails, home paths); `hf upload` only with confirm == 'yes' AND a clean scrub."""
    if confirm != "yes": return dict(rc=3, error="upload needs --confirm yes (the author's explicit go)")
    scrub = scrub_cmd or ["python3", "-I", f"{CRATER}/tools/scrub_for_public.py", src_dir]
    r = run(scrub, capture_output=True, text=True)
    if r.returncode != 0: return dict(rc=1, error="scrub found issues, nothing uploaded", scrub=(r.stdout or "")[-2000:])
    u = run(["hf", "upload", repo, src_dir, "."], capture_output=True, text=True)
    return dict(rc=u.returncode, scrub="CLEAN", out=(u.stdout or "")[-500:])


# --- image ---------------------------------------------------------------------------------------------------------------------------------
KEEP = ("results/configs", "results/crater_q_dataset_v2", "results/crater_q_dataset_v1", "results/crater15_dataset/sft_n1_273.jsonl", "results/crater15_dataset/sft_n1_273_condensed_final.jsonl", "results/crater15_dataset/sft_n1_273_moveonly.jsonl", "results/crater15_dataset/sft_n1_273.manifest.json", "results/crater15_dataset/sft.jsonl", "results/crater15_eval/manifest.json", "results/p2_locked_dataset/sft_locked.jsonl", "results/p2_locked_dataset/sft_locked_short150.jsonl", "results/p2_locked_dataset/manifest.json")
PROBE_CODE = ("probe/graders.py", "probe/transfer_v3/mathcheck.py", "probe/transfer_v3/scorer.py")
def probe_keep(rel):
    """ only the transfer CODE (+ public manifests) goes into the image. The items (items_A/B/C.jsonl, GPQA-derived), cache/, results, GPQA files never do (they come from the private Volume at eval time)."""
    if rel in PROBE_CODE or rel in ("probe", "probe/transfer_v3", "probe/transfer_final"): return True
    if not rel.startswith("probe/transfer_final/"): return False
    name = rel.split("/")[-1]; parts = rel.split("/")
    if "cache" in parts or "results" in parts or "gpqa" in rel.lower() or name.startswith("items_") or ".bak" in name: return False
    return name.endswith((".py", ".json", ".md")) and "__pycache__" not in parts
def crater_ignore(path):
    """True = leave out of the image. Code only (~50 MB): keep results/ only for KEEP; drop archive, runs*, caches, backups, big jsonl."""
    rel = (os.path.relpath(str(path), LOCAL_CRATER) if os.path.isabs(str(path)) else str(path)).replace(os.sep, "/")   # real SDK passes paths RELATIVE to the add_local_dir root (mount.py), not absolute
    if rel == ".": return False
    parts = rel.split("/"); name = parts[-1]
    if "__pycache__" in parts or ".bak" in name or name.endswith((".pyc", ".log", ".png")) or ".bak" in rel: return True
    if parts[0] in ("archive", "runs", "run", "runs-judge", "runs-sftb", "runs-shots", "handoffs", "paper", "report", "research", "analysis", "hedgewars", "poc"): return True
    if parts[0] == "probe": return not probe_keep(rel)
    if parts[0] == "results":
        if any(k == rel or k.startswith(rel + "/") or rel.startswith(k + "/") for k in KEEP): return False
        return True
    return False


OVERLAYS = [   # (local path under halo-private or crater, path in the image): halo-private working-tree files = 1.3.0 + our edits (verified 1.3.0-identical at HEAD)
    *[(f"{LOCAL_HALO}/{p}", f"{HALO}/{p}") for p in (
        "halo/configs/grpo_environmental.py", "halo/env.py", "halo/trainers/sft.py", "halo/trainers/persample_loss.py",
        "halo/trainers/grpo/environmental/trainer.py", "halo/trainers/grpo/environmental/step_batch.py", "halo/trainers/grpo/environmental/reasoning.py",
        "halo/trainers/grpo/environmental/reward_shuffle.py", "halo/trainers/grpo/environmental/moves_per_update.py", "halo/trainers/grpo/environmental/persample_rows.py",
        "halo/callbacks/full_state_checkpoint.py", "halo/callbacks/run_tables.py")],
    (f"{LOCAL_CRATER}/halo-image/hopper-1.3.0/registry.py", f"{HALO}/halo/environments/registry.py"),
]
PR469_PATCH = (f"{LOCAL_CRATER}/halo-image/patches/pr469_engine_view.patch", "/tmp/pr469_engine_view.patch")   # applied AFTER our overlays (disjoint files)


def build_image():
    img = (modal.Image.from_registry(TRAINER_IMAGE).entrypoint([])
           .run_commands("python3 -m venv --without-pip /opt/vllm-env")
           .dockerfile_commands([f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
                                 f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches", f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat"])
           .run_commands("printf '%s\\n' '#!/bin/bash' 'export PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat PYTHONSAFEPATH=1' "
                         f"'export VLLM_NCCL_SO_PATH={VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2' "
                         "'export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1' "
                         "'exec /opt/vllm-env/bin/python -m vllm.entrypoints.cli.main serve \"$@\"' > /usr/local/bin/vllm-serve && chmod +x /usr/local/bin/vllm-serve")
           .env({"PYTHONPATH": f"{HALO}:{CRATER}", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "HF_HOME": f"{VOL}/hf", "HF_DATASETS_CACHE": f"{VOL}/hf/datasets",
                 "TMPDIR": f"{VOL}/tmp", "RAY_TMPDIR": "/tmp/ray", "HALO_DATA_ROOT": VOL, "HOME": HOME, "HALO_DIR": HALO, "VLLM_CMD": "vllm-serve", "CRATER_ROOT": CRATER})
           .pip_install("reasoning-gym==0.1.25")   # module was MISSING in the real image (image check): transfer grading needs it
           .add_local_dir(LOCAL_CRATER, CRATER, copy=True, ignore=crater_ignore))
    for local, remote in OVERLAYS: img = img.add_local_file(local, remote, copy=True)
    img = img.add_local_file(*PR469_PATCH, copy=True).run_commands(f"cd {HALO} && patch -p1 --no-backup-if-mismatch < {PR469_PATCH[1]}")
    return img


image = build_image()
app = modal.App("crater-lineage")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
secrets = [modal.Secret.from_name(SECRET_NAME)]
retries = modal.Retries(max_retries=2, initial_delay=0.0, backoff_coefficient=1.0)   # preemption restarts; each attempt gets a fresh 24 h
def _pin(g): return g.replace(":", "!:", 1) if ":" in g else g + "!"   # "H100!:2" parses (type "H100!", count 2): "!" = no automatic upgrade to H200 (same price)
_pin_on = bool(os.environ.get("CRATER_MODAL_GPU_PIN"))
_gpu1 = _pin(GPU_1) if _pin_on else GPU_1
_gpu2 = _pin(GPU_2) if _pin_on else GPU_2
common = dict(image=image, volumes={VOL: volume}, secrets=secrets, timeout=T_CPU)   # CPU functions (upload/copy-off/ready/smoke_cpu/fetch_base): 1.2 h


@app.function(gpu=_gpu1, retries=retries, **dict(common, timeout=T_1GPU))
def run_stage_1gpu(stage: str, run_id: str) -> dict: return execute_stage(stage, run_id, volume)


@app.function(gpu=_gpu2, retries=retries, **dict(common, timeout=T_2GPU))
def run_stage_2gpu(stage: str, run_id: str) -> dict: return execute_stage(stage, run_id, volume)


SMOKE_CHECKS = (("nvidia_smi", "nvidia-smi -L", True), ("vllm_wrapper", "test -x /usr/local/bin/vllm-serve && echo ok", False),
                ("vllm_import", "/opt/vllm-env/bin/python -c 'import vllm;print(vllm.__version__)'", False),
                ("halo_version", f"cd {HALO} && python3 -c \"import halo;print(getattr(halo,'__version__','?'))\"", False),
                ("registry", f"cd {HALO} && python3 -c \"from halo.environments.registry import resolve_environment as r;print([r(n).name for n in ('crater','crater_spiral','crater_p1_selfplay')])\"", False),
                ("rolling_state", f"ls {HALO}/halo/callbacks/full_state_checkpoint.py && grep -c full_state_every {HALO}/halo/configs/grpo_environmental.py", False),
                ("code_baked", f"ls {CRATER}/tools/train_stage.sh {CRATER}/crater15 | head -3", False),
                ("sft_data_baked", f"wc -l {CRATER}/results/crater15_dataset/sft_n1_273.jsonl {CRATER}/results/configs/T2_sft.yaml", False),
                # (mini lineage): everything the in-container queue needs that does not need a GPU
                ("pyyaml", "python3 -c 'import yaml;print(yaml.__version__)'", False),
                ("minilineage_queue_plan", f"python3 {CRATER}/tools/queue_runner.py run --config {CRATER}/results/configs/lineage_queue_minilineage.yaml --workdir /tmp/qw-mini --gpus 2 --dry-run | tail -4", False),
                ("minilineage_budget", f"python3 {CRATER}/tools/minilineage.py budget | tail -3", False),
                ("eval_ids_seed_guard", f"python3 -I {CRATER}/tools/rented_eval_helper.py ids --manifest {CRATER}/results/crater15_eval/manifest.json --n 8 --stage 1", False),
                ("rented_eval_dry", f"CRATER_DIR={CRATER} VLLM_CMD=vllm-serve CLIENT_PY=python3 HF_CLI=hf bash {CRATER}/tools/rented_eval.sh --dry-run --no-setup --weights /tmp/w --base-weights /tmp/b --light 8 check_format serve games gate stop-server | tail -6", False),
                ("transfer_code_no_items", f"ls {CRATER}/probe/transfer_final/run_base_eval.py {CRATER}/probe/transfer_v3/scorer.py && test ! -e {CRATER}/probe/transfer_final/items_A.jsonl && echo items-not-in-image", False),
                ("reasoning_gym", "python3 -c 'import reasoning_gym;print(\"ok\")' || echo 'MISSING: pip install reasoning-gym==0.1.25 for transfer grading'", False),
                ("hf_upload_import", f"python3 -I {CRATER}/tools/hf_upload.py --help | head -2; python3 -c 'import huggingface_hub;print(huggingface_hub.__version__)'", False),
                ("ray_init", "python3 -c 'import ray,time;t=time.time();ray.init(include_dashboard=False);print(\"ray init OK s\",round(time.time()-t,1));ray.shutdown()' 2>&1 | grep -i 'ray init OK\\|Exception' | head -3; echo RAY_TMPDIR=$RAY_TMPDIR", False),
                ("eval_client", f"python3 -I {CRATER}/crater15/base_selfplay_eval.py run --help | head -2", False))   # t6_halo_file check dropped (question branch dropped)


def smoke_checks(gpu, volume):
    out = {}
    for k, c, needs_gpu in SMOKE_CHECKS:
        if needs_gpu and not gpu: continue
        r = subprocess.run(["bash", "-c", c], capture_output=True, text=True); out[k] = dict(rc=r.returncode, out=(r.stdout + r.stderr)[-(2500 if k.startswith("ray_") else 400):])
    os.makedirs(f"{VOL}/W/smoke", exist_ok=True); open(f"{VOL}/W/smoke/probe", "w").write(str(time.time())); volume.commit(); volume.reload()
    return out


@app.function(gpu=_gpu2, **common)
def smoke() -> dict:
    """Drill (minutes, 2 GPUs): GPUs, vllm-serve wrapper, imports of the overlaid Halo files + crater envs, volume write/commit/reload. No training."""
    return smoke_checks(True, volume)


@app.function(**common)   # CPU only (about 0.1 USD/h): the same image checks WITHOUT a GPU, run BEFORE any GPU money)
def smoke_cpu() -> dict:
    return smoke_checks(False, volume)


@app.local_entrypoint()
def smoke_print():
    """ like smoke_cpu_print but on the 2-GPU smoke container (about 2 min, 0.3 USD): prints every check."""
    res = smoke.remote(); print(json.dumps(res, indent=1)); sys.exit(0)


@app.local_entrypoint()
def smoke_cpu_print():
    """ `modal run tools/modal_app.py::smoke_cpu_print` PRINTS the result of smoke_cpu (a bare `modal run ::smoke_cpu` is silent)."""
    res = smoke_cpu.remote(); print(json.dumps(res, indent=1)); bad = [k for k, v in res.items() if v.get("rc") or "MISSING" in v.get("out", "")]
    print("SMOKE_CPU", "FAILED: " + ", ".join(bad) if bad else "OK"); sys.exit(1 if bad else 0)


@app.function(**common)   # CPU only
def fetch_base(repo: str = BASE_REPO, revision: str = BASE_REV) -> dict:
    cmd = ["hf", "download", repo, "--local-dir", f"{VOL}/base"] + (["--revision", revision] if revision else [])
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ)); volume.commit()   # HF_TOKEN comes from the Modal secret
    return dict(rc=r.returncode, out=(r.stdout + r.stderr)[-500:])


@app.function(gpu=_gpu1, retries=retries, **dict(common, timeout=T_GATE))
def evaluate_fn(stage: str, run_id: str) -> dict: return execute_stage(stage, run_id, volume)


try: _priv_vol = modal.Volume.from_name(PRIV_NAME, create_if_missing=True)
except Exception: _priv_vol = None
def _ro(v): return v.read_only() if hasattr(v, "read_only") else v        # UNPROVEN: needs a modal version with Volume.read_only(); otherwise mounted read-write (we never write there)
api_secrets = [modal.Secret.from_name(os.environ["CRATER_MODAL_API_SECRET"])] if os.environ.get("CRATER_MODAL_API_SECRET") else []   # teacher API key secret (name only), only if the author sets it at launch


@app.function(gpu=_gpu1, retries=retries, image=image, volumes={VOL: volume, PRIV: _ro(_priv_vol)}, secrets=secrets + api_secrets, timeout=T_EVAL)   # the ONLY function that sees the private transfer items
def eval_fn(stage: str, run_id: str) -> dict: return execute_stage(stage, run_id, volume)


@app.function(**common)   # CPU, cheap: the local runner polls it so a GPU is never held while the parent stage is still training
def ready_fn(stage: str) -> list:
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    return missing_parents(stage)


def run_py(argv, cwd=None, run=subprocess.run):
    r = run(argv, capture_output=True, text=True, cwd=cwd); return r.returncode, ((r.stdout or "") + (r.stderr or ""))[-3000:]


def execute_upload(stage, owner, prune, volume, vol=VOL, run=subprocess.run):
    """ weights of one stage -> HF (tools/hf_upload.py: verify before any prune; never the optimizer state). Never raises; rc != 0 = 'weights only on the Volume'."""
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    sd = stage_dir(stage, vol)
    if not os.path.exists(done_file(stage, vol)): return dict(stage=stage, rc=4, error="stage not DONE on the Volume")
    if os.environ.get("CRATER_ALLOW_PRUNE") != "1": prune = "no"      # never delete a checkpoint, curve or full state until the author says so (after the closing checklist)
    rc, out = run_py(["python3", "-I", f"{CRATER}/tools/hf_upload.py", "upload", "--stage", stage, "--stage-dir", sd, *(["--owner", owner] if owner else []), "--prune", prune], run=run)
    try: volume.commit()
    except Exception as e: print("volume.commit:", e, flush=True)
    return dict(stage=stage, rc=rc, out=out, warning=None if rc == 0 else f"WARNING: weights of {stage} only on the Volume (HF upload not verified)")


@app.function(**common)   # CPU, network only
def upload_weights_fn(stage: str, owner: str, prune: str) -> dict: return execute_upload(stage, owner, prune, volume)


def _du(path):
    n = b = 0
    for r, _d, fs in os.walk(path):
        for f in fs:
            try: b += os.path.getsize(os.path.join(r, f)); n += 1
            except OSError: pass
    return n, b


def execute_inventory(volume, vol=VOL, api=None):
    """ READ-ONLY inventory. Volume: per stage dir the checkpoint-* dirs (bytes, weights-only or with full state) and the other top-level entries (bytes, files). HF: every repo (model + dataset)
    of the token's own user: private flag, files with size and LFS sha256 (no downloads). Nothing is written, nothing deleted."""
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    out = {"volume": {}, "hf": {}}
    sroot = f"{vol}/W/stages"
    for st in sorted(os.listdir(sroot)) if os.path.isdir(sroot) else []:
        sd = f"{sroot}/{st}"; e = {"marks": [m for m in ("DONE", "FAILED", "FINAL_PATH") if os.path.exists(f"{sd}/{m}")], "ckpts": {}, "other": {}}
        for n in sorted(os.listdir(sd)):
            pth = f"{sd}/{n}"
            if n == "ckpt" and os.path.isdir(pth):
                for c in sorted(os.listdir(pth)):
                    cp = f"{pth}/{c}"
                    if os.path.isdir(cp) and c.startswith("checkpoint-"):
                        names = os.listdir(cp); nf, nb = _du(cp)
                        e["ckpts"][c] = {"bytes": nb, "files": nf, "safetensors": sum(f.endswith(".safetensors") for f in names), "full_state": any(f.startswith(("optimizer", "rng_state", "full_state")) for f in names)}
                    elif os.path.isfile(cp): e["other"][f"ckpt/{c}"] = {"bytes": os.path.getsize(cp)}
                    elif os.path.isdir(cp): nf, nb = _du(cp); e["other"][f"ckpt/{c}"] = {"bytes": nb, "files": nf}
            elif os.path.isdir(pth): nf, nb = _du(pth); e["other"][n] = {"bytes": nb, "files": nf}
            else: e["other"][n] = {"bytes": os.path.getsize(pth)}
        for hj in ("hf_upload.json",):
            if os.path.exists(f"{sd}/{hj}"):
                try: j = json.load(open(f"{sd}/{hj}")); e["hf_upload"] = {k: j.get(k) for k in ("ok", "repo", "uploaded", "left_on_volume", "problems")}
                except Exception: pass
        out["volume"][st] = e
    top = {}
    for n in sorted(os.listdir(vol)):
        pth = f"{vol}/{n}"
        if n == "W": continue
        if os.path.isdir(pth): nf, nb = _du(pth); top[n] = {"bytes": nb, "files": nf}
        else: top[n] = {"bytes": os.path.getsize(pth)}
    out["volume_top"] = top
    try:
        sys.path.insert(0, f"{CRATER}/tools"); import hf_upload as H
        api = api or H.get_api(); me = api.whoami().get("name"); out["hf"]["owner"] = me
        for kind, fn in (("model", api.list_models), ("dataset", api.list_datasets)):
            for r in fn(author=me):
                info = api.repo_info(r.id, repo_type=kind, files_metadata=True); fs = {}
                for sib in info.siblings or []:
                    lfs = getattr(sib, "lfs", None); sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
                    fs[sib.rfilename] = {"size": sib.size, "sha256": sha}
                out["hf"][r.id] = {"type": kind, "private": info.private, "files": fs}
    except Exception as e: out["hf"]["error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return out


@app.function(**common)   # CPU, read-only)
def inventory_fn() -> dict: return execute_inventory(volume)


def execute_ckpts(stage, dir_name, repo, exclude, prefix, public, dry, parent, only, include_final, volume, vol=VOL, run=subprocess.run):
    """ every settled weights checkpoint of W/stages/<dir_name> -> HF repo (tools/hf_upload.py ckpts). Never raises; read-only on the Volume; can run in a loop (skips verified files)."""
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    argv = ["python3", "-I", f"{CRATER}/tools/hf_upload.py", "ckpts", "--stage", stage, "--dir-name", dir_name, "--repo-id", repo, "--root", vol, "--exclude-steps", exclude, "--prefix", prefix, "--parent", parent]
    if only: argv += ["--only-steps", only]
    if include_final == "yes": argv.append("--include-final")
    if public == "yes": argv.append("--public")
    if dry == "yes": argv.append("--dry-run")
    rc, out = run_py(argv, run=run)
    return dict(stage=stage, dir=dir_name, repo=repo, rc=rc, out=(out or "")[-6000:])


@app.function(**common)   # CPU, network only)
def upload_ckpts_fn(stage: str, dir_name: str, repo: str, exclude: str, prefix: str, public: str, dry: str, parent: str, only: str, include_final: str) -> dict: return execute_ckpts(stage, dir_name, repo, exclude, prefix, public, dry, parent, only, include_final, volume)


def execute_artifacts(subdir, repo, volume, vol=VOL, api=None):
    """ (4): a staged folder of SMALL artifacts (datasets, configs, plans, decisions; NO GPQA items, no secrets) from the Volume -> PRIVATE dataset repo; verify every file by size. Never public."""
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    src = f"{vol}/{subdir}"
    if not os.path.isdir(src): return dict(ok=False, error="no such folder on the Volume")
    sys.path.insert(0, f"{CRATER}/tools"); import hf_upload as H
    api = api or H.get_api(); api.create_repo(repo, private=True, exist_ok=True, repo_type="dataset")
    H.retry(lambda: api.upload_folder(folder_path=src, repo_id=repo, repo_type="dataset", path_in_repo=".", commit_message="artifacts snapshot", ignore_patterns=["*gpqa*", "*.pt", "*.safetensors"]), 5, time.sleep, "upload artifacts")
    idx = {e.path: e.size for e in api.list_repo_tree(repo, repo_type="dataset", recursive=True) if getattr(e, "size", None) is not None}
    bad = []; n = 0
    for r, _d, fs in os.walk(src):
        for f in fs:
            rel = os.path.relpath(os.path.join(r, f), src); n += 1
            if "gpqa" in rel.lower(): continue
            if idx.get(rel) != os.path.getsize(os.path.join(r, f)): bad.append(rel)
    info = api.repo_info(repo, repo_type="dataset")
    return dict(ok=not bad, repo=repo, private=info.private, files=n, remote_files=len(idx), problems=bad[:10])


@app.function(**common)
def upload_artifacts_fn(subdir: str, repo: str) -> dict: return execute_artifacts(subdir, repo, volume)


def execute_copy_off(stage, private, volume, vol=VOL, run=subprocess.run):
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    rc, out = run_py(["python3", "-I", f"{CRATER}/tools/copy_off.py", "pack", "--stage-dir", stage_dir(stage, vol), *(["--private"] if private == "yes" else [])], run=run)
    try: volume.commit()
    except Exception as e: print("volume.commit:", e, flush=True)
    return dict(stage=stage, rc=rc, out=out)


@app.function(**common)   # CPU: writes COPYOFF.tar.gz + COPYOFF_MANIFEST.json into the stage dir; pull with tools/pull_results.sh
def copy_off_fn(stage: str, private: str = "no") -> dict: return execute_copy_off(stage, private, volume)


@app.function(**common)   # CPU: upload proof (private TEST repo, verify, pull back, verify) of an existing stage dir
def upload_proof_fn(stage: str, owner: str) -> dict:
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    rc, out = run_py(["python3", "-I", f"{CRATER}/tools/hf_upload.py", "proof", "--stage", stage, "--stage-dir", stage_dir(stage), *(["--owner", owner] if owner else []), "--pull-dest", f"{VOL}/tmp/upload_proof_pull"])
    try: volume.commit()
    except Exception as e: print("volume.commit:", e, flush=True)
    return dict(stage=stage, rc=rc, out=out)


@app.function(**common)
def upload_fn(src_dir: str, repo: str, confirm: str) -> dict:
    volume.reload(); t_up = time.time(); r = upload_gate(src_dir, repo, confirm)
    if isinstance(r, dict): r["upload_s"] = round(time.time() - t_up, 1)   # upload time for the stage record
    return r


def session1_command(root, vol=VOL, halo_dir=HALO):
    """The container-side command of session 1 = the real smoke_bench on stages S0..S3 with a 1-GPU bill, per-stage budgets and the cap."""
    c = SESSION1
    return ["python3", f"{CRATER}/tools/smoke_bench.py", "--phase", "rented", "--stages", c["stages"], "--skip-local", "--modal", "--go", "--fail-fast", "--machine-gpus", "1",
            "--rate", str(RATE_USD_PER_GPU_H), "--max-usd", str(c["max_usd"]), "--max-minutes", str(c["max_minutes"]), "--stage-budget", c["budgets"], "--root", root,
            "--halo-dir", halo_dir, "--base-weights", f"{vol}/base", "--vllm-venv", "/opt/vllm-env", "--eval-root", f"{vol}/W/eval", "--workdir", CRATER, "--poll", "2", "--heartbeat-s", "30"]


def emit(tag, obj): print(f"@@{tag} " + json.dumps(obj, default=str), flush=True)   # parsed by the LOCAL runner tools/modal_session.py


def fwd_logs(offs, base, maxb=200000):   # forward NEW bytes of the stage logs as '@@LOG' lines (read-only, never raises, trainer untouched); the local runner feeds tools/live_metrics.py
    try:
        import glob as _g
        for f in _g.glob(f"{base}/stages/*/stage.log") + _g.glob(f"{base}/*/stage.log") + _g.glob(f"{base}/*/*.log"):
            try:
                sz = os.path.getsize(f); o = offs.get(f, 0)
                if sz < o: o = 0
                if sz - o > maxb: o = sz - maxb
                if sz == o: offs[f] = o; continue
                with open(f, "rb") as fh: fh.seek(o); b = fh.read(sz - o)
                offs[f] = sz; emit("LOG", {"s": os.path.basename(os.path.dirname(f)), "t": b.decode("utf-8", "replace")})
            except Exception: pass
    except Exception: pass


def session1_upload_proof(root, owner, vol=VOL, run=subprocess.run, loader=None):
    """ after S3 (20 real SFT steps, step-10 save): the S3 run dir (ckpt/ + FINAL_PATH) -> PRIVATE test repo <owner or token user>/crater-upload-test: upload, verify, pull back, verify, vLLM loads the pulled copy. upload_mb_s is returned."""
    stage_dir_ = f"{root}/S3/run"
    if not os.path.isdir(f"{stage_dir_}/ckpt"): return dict(rc=4, error="no S3 checkpoint to upload")
    pulled = f"{root}/upload_proof_pull"
    rc, out = run_py(["python3", "-I", f"{CRATER}/tools/hf_upload.py", "proof", "--stage", "T2_sft", "--stage-dir", stage_dir_, "--pull-dest", pulled, *(["--owner", owner] if owner else [])], run=run)
    res = dict(rc=rc, out=out[-1500:])
    try: res.update({k: v for k, v in json.load(open(f"{stage_dir_}/upload_proof.json")).items() if k in ("repo", "upload_s", "upload_bytes", "upload_mb_s", "verify_s", "proof", "ok")})
    except (OSError, ValueError): pass
    if rc == 0:
        lrc, lout = (loader or ML.run_rented)(root, pulled, f"{vol}/base", "s1-pulled", 8011, [], ["check_format", "serve", "stop-server"], "rented_pulled_load.log")
        res["pulled_load_rc"] = lrc; res["pulled_load_s"] = ML.served_s(lout); res["rc"] = lrc
    return res


def execute_session1(run_id, volume, vol=VOL, popen=subprocess.Popen, now=time.time, sleep=time.sleep, hb_s=30.0, cmd=None, env=None, upload_proof="yes", owner="", proof=None):
    """Container body of session 1. Streams '@@STAGE' lines as stage verdicts appear so a local kill still leaves the numbers on the client.
    gpu_seconds = wall seconds of this function (the billed GPU time, container start to end); never raises."""
    t0 = now(); root = f"{vol}/W/session1/{run_id}"; emit("START", dict(run_id=run_id, utc=time.strftime("%FT%TZ", time.gmtime(t0)), cap=SESSION1))
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    if not os.path.isdir(f"{vol}/base"): emit("ERROR", dict(error=f"{vol}/base missing: run fetch_base first (CPU)")); return dict(rc=4, gpu_seconds=round(now() - t0, 1), error="no base weights")
    os.makedirs(root, exist_ok=True); psamp = PROF.start(root, "container_sampler") if PROF else None   #
    p = popen(cmd or session1_command(root, vol), stdout=open(f"{root}/session.log", "a"), stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {"CRATER_MODAL": "1"})), start_new_session=True)
    seen = set(); last_hb = t0
    def scan():
        for st in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            if st in seen or not os.path.isdir(f"{root}/{st}") or not any(os.path.exists(f"{root}/{st}/{v}") for v in ("PASS", "FAIL", "PENDING")): continue
            seen.add(st); rec = {"stage": st}
            for k in ("metrics", "verdict"):
                try: rec[k] = json.load(open(f"{root}/{st}/{k}.json"))
                except (OSError, ValueError): rec[k] = None
            try: rec["profile"] = json.load(open(f"{root}/{st}/profile/stage.json"))   #
            except (OSError, ValueError): rec["profile"] = None
            try: rec["seconds"] = json.load(open(f"{root}/state.json"))["stages"][st].get("seconds")
            except (OSError, ValueError, KeyError): rec["seconds"] = None
            emit("STAGE", rec)
            try: volume.commit()
            except Exception as e: print("volume.commit:", e, flush=True)
    _offs = {}
    while p.poll() is None:
        sleep(2.0); scan(); fwd_logs(_offs, root)
        if now() - last_hb >= hb_s: last_hb = now(); emit("HB", dict(elapsed_s=round(now() - t0), stages_done=sorted(seen)))
    scan(); rc = p.returncode
    if PROF: PROF.stop(psamp)   #
    try: state = json.load(open(f"{root}/state.json"))
    except (OSError, ValueError): state = {}
    res = dict(rc=rc, gpu_seconds=round(now() - t0, 1), rate=RATE_USD_PER_GPU_H, state=state, stages=sorted(seen))
    if rc == 0 and upload_proof == "yes":   # behind the same --go; a failed proof does not change the S0..S3 verdicts but is reported (UPLOAD)
        up = (proof or session1_upload_proof)(root, owner, vol); res["upload_proof"] = up; res["upload_mb_s"] = up.get("upload_mb_s"); emit("UPLOAD", up)
    res["gpu_seconds"] = round(now() - t0, 1); emit("END", res)
    try: volume.commit()
    except Exception as e: print("volume.commit:", e, flush=True)
    return res


@app.function(gpu=_gpu1, timeout=SESSION1["timeout_s"], image=image, volumes={VOL: volume}, secrets=secrets)   # NO retries: a preemption must not silently double the bill
def session1_fn(run_id: str, upload_proof: str = "yes", owner: str = "") -> dict: return execute_session1(run_id, volume, upload_proof=upload_proof, owner=owner)


# --- END-TO-END MINI LINEAGE on ONE H100:2 container -----------------------------------------------------------------------------------
def minilineage_queue_command(w, vol=VOL, plan="full"):
    """The REAL queue runner inside the container; stage commands are in results/configs/lineage_queue_minilineage.yaml (T2 -> gate -> T4; T6/T8 dropped)."""
    return ["python3", f"{CRATER}/tools/queue_runner.py", "run", "--config", f"{CRATER}/results/configs/{ML.PLANS[plan]['config']}", "--workdir", w, "--gpus", "2",
            "--min-free-gb", "0", "--rate-usd-per-hour", str(RATE_USD_PER_GPU_H), "--poll", "5"]


def write_authorisation(w, plan="full"):
    """the author's go is the local `modal_session.py --mode mini --go`; the container then writes the AUTHORISED file the real queue runner insists on (stages, usd cap, per-stage max hours)."""
    P = ML.PLANS[plan]; auth = {"stages": list(P["stages"]), "usd_cap": MINI["queue_usd_cap"], "max_hours": {k: round(v / 60.0, 4) for k, v in P["budget_min"].items()}, "note": "written by modal_app.execute_minilineage after the local --go"}
    os.makedirs(w, exist_ok=True); json.dump(auth, open(f"{w}/AUTHORISED", "w"), indent=1); return auth


def execute_minilineage(run_id, kill_resume, volume, vol=VOL, popen=subprocess.Popen, now=time.time, sleep=time.sleep, hb_s=30.0, cmd=None, env=None, poll=2.0, upload_proof="yes", owner="", plan="full"):
    """Container body of the mini lineage: runs queue_runner.py, streams '@@STAGE' as each stage's mini_verdict.json appears, '@@HB' every hb_s, '@@END' with the phase table. Never raises."""
    t0 = now(); w = f"{vol}/W/minilineage/{run_id}"; emit("START", dict(run_id=run_id, utc=time.strftime("%FT%TZ", time.gmtime(t0)), cap=MINI, kill_resume=kill_resume, gpus=2, rate=RATE_USD_PER_GPU_H))
    try: volume.reload()
    except Exception as e: print("volume.reload:", e, flush=True)
    if not os.path.isdir(f"{vol}/base"): emit("ERROR", dict(error=f"{vol}/base missing: run fetch_base first (CPU)")); return dict(rc=4, gpu_seconds=round(now() - t0, 1), error="no base weights")
    write_authorisation(w, plan)
    full_env = dict(os.environ, **(env or {"CRATER_MODAL": "1", "CRATER_MINI_KILL_RESUME": kill_resume, "CRATER_MINI_BASE": f"{vol}/base", "HALO_DIR": HALO, "VLLM_CMD": "vllm-serve", "CRATER_MINI_UPLOAD": "0" if upload_proof == "no" else "1", "CRATER_HF_OWNER": owner, "PRIVATE_ITEMS_DIR": PRIV, "CRATER_DIR": CRATER}))
    committer = Committer(volume, w, poll=10.0); committer.start(); psamp = PROF.start(w, "container_sampler") if PROF else None   #
    p = popen(cmd or minilineage_queue_command(w, vol, plan), stdout=open(f"{w}/queue.log", "a"), stderr=subprocess.STDOUT, env=full_env, start_new_session=True)
    seen, recs, last_hb = set(), {}, t0
    def scan(final=False):
        for st in ML.PLANS[plan]["stages"]:
            if st in seen: continue
            d = f"{w}/stages/{st}"; v = None
            try: v = json.load(open(f"{d}/mini_verdict.json"))
            except (OSError, ValueError): pass
            if v is None and final and os.path.isdir(d):
                qs = {}
                try: qs = json.load(open(f"{w}/state.json"))["stages"].get(st, {})
                except (OSError, ValueError, KeyError): pass
                v = {"verdict": "FAIL", "reason": f"no verdict written: queue status {qs.get('status')} {qs.get('reason') or ''}".strip(), "checks": []}
            if v is None: continue
            seen.add(st); rec = {"stage": st, "verdict": v, "metrics": None, "seconds": None}
            try: rec["metrics"] = json.load(open(f"{d}/mini_metrics.json"))
            except (OSError, ValueError): pass
            try: rec["seconds"] = json.load(open(f"{w}/state.json"))["stages"][st].get("seconds")
            except (OSError, ValueError, KeyError): pass
            recs[st] = rec; emit("STAGE", rec)
            try: volume.commit()
            except Exception as e: print("volume.commit:", e, flush=True)
    _offs = {}
    while p.poll() is None:
        sleep(poll); scan(); fwd_logs(_offs, w)
        if now() - last_hb >= hb_s:
            last_hb = now(); hb = {}
            try: hb = json.load(open(f"{w}/heartbeat"))
            except (OSError, ValueError): pass
            emit("HB", dict(elapsed_s=round(now() - t0), stages_done=sorted(seen), queue=hb))
    rc = p.returncode; scan(final=True); committer.stop()
    if PROF: PROF.stop(psamp)   #
    try: qstate = json.load(open(f"{w}/state.json"))
    except (OSError, ValueError): qstate = {}
    res = dict(rc=rc, gpu_seconds=round(now() - t0, 1), rate=RATE_USD_PER_GPU_H, gpus=2, state=qstate, stages=sorted(seen), kill_resume=kill_resume,
               phases={s: (recs[s]["metrics"] or {}).get("phases") for s in recs}, queue_usd=round(sum(v.get("usd", 0.0) for v in qstate.get("stages", {}).values()), 3))
    emit("END", res)
    return res


@app.function(gpu=_gpu2, timeout=MINI["timeout_s"], image=image, volumes={VOL: volume, PRIV: _ro(_priv_vol)}, secrets=secrets)   # NO retries: a preemption must not silently double the bill. the private Volume (transfer items) is mounted for the evaluation slice
def minilineage_fn(run_id: str, kill_resume: str = "auto", upload_proof: str = "yes", owner: str = "", plan: str = "full") -> dict: return execute_minilineage(run_id, kill_resume, volume, upload_proof=upload_proof, plan=plan, owner=owner)


def function_for(stage): return run_stage_2gpu if STAGES[stage]["gpus"] == 2 else run_stage_1gpu


@app.local_entrypoint()
def run_stage(stage: str, run_id: str = "lineage", wait_h: float = 30.0):
    if stage not in STAGES: raise SystemExit(f"unknown stage {stage}; known: {sorted(STAGES)}")
    kind = STAGES[stage]["kind"]
    if kind == "eval":   # separate eval queue: wait (CPU polls) until the parent weights are DONE, then one GPU container
        miss = wait_parents(stage, ready_fn.remote, wait_h * 3600)
        if miss: print(json.dumps(dict(stage=stage, rc=75, error=f"parents not DONE after {wait_h} h: {miss}"))); sys.exit(75)
    res = (evaluate_fn if kind == "gate" else eval_fn if kind == "eval" else function_for(stage)).remote(stage, run_id)
    print(json.dumps(res)); sys.exit(res.get("rc", 1))


@app.local_entrypoint()
def wait_ready(stage: str, wait_h: float = 30.0):
    """ CPU-only wait until the parent stage(s) of an eval stage are DONE on the Volume (the queue starts billing the GPU stage only after this returns 0)."""
    miss = wait_parents(stage, ready_fn.remote, wait_h * 3600)
    if miss: print(json.dumps(dict(stage=stage, rc=75, error=f"parents not DONE after {wait_h} h: {miss}"))); sys.exit(75)
    print(json.dumps(dict(stage=stage, ready=True))); sys.exit(0)


def wait_parents(stage, ready, timeout_s, sleep=time.sleep, poll=180.0, now=time.time):
    t0 = now()
    while True:
        miss = ready(stage)
        if not miss: return []
        if now() - t0 > timeout_s: return miss
        sleep(poll)


@app.local_entrypoint()
def upload_weights(stage: str, owner: str = "", prune: str = "no"):
    """Weights of a DONE stage -> Hugging Face (private repo crater-<stage>; public only by the author's hand). rc 1 = not verified: the weights are then ONLY on the Volume (warning printed)."""
    res = upload_weights_fn.remote(stage, owner or os.environ.get("CRATER_HF_OWNER", ""), prune); print(json.dumps(res)); 
    if res.get("warning"): print(res["warning"], file=sys.stderr)
    sys.exit(res.get("rc", 1))


@app.local_entrypoint()
def inventory(out: str = "inventory.json"):
    """ read-only Volume + HF inventory (CPU container, cents). Writes JSON to --out (private: stays on this host)."""
    res = inventory_fn.remote(); json.dump(res, open(out, "w"), indent=1); print("inventory written:", out, len(res.get("volume", {})), "stages;", len([k for k in res.get("hf", {}) if "/" in k]), "HF repos")


@app.local_entrypoint()
def upload_ckpts(stage: str, dir_name: str, repo: str, exclude: str = "", prefix: str = "", public: str = "no", dry: str = "yes", parent: str = "", only: str = "", include_final: str = "no"):
    """ weights-only checkpoints (every settled one except --exclude steps) -> HF repo. dry=yes lists only (default). public=yes only for repos the plan file (results/hf_upload_plan.md) marks PUBLIC."""
    res = upload_ckpts_fn.remote(stage, dir_name, repo, exclude, prefix, public, dry, parent, only, include_final); print(res["out"][-3000:]); print("RC", res["rc"]); sys.exit(res["rc"])


@app.local_entrypoint()
def upload_artifacts(subdir: str, repo: str):
    """ Volume folder -> PRIVATE HF dataset repo (verified by size)."""
    res = upload_artifacts_fn.remote(subdir, repo); print(json.dumps(res)); sys.exit(0 if res.get("ok") else 1)


@app.local_entrypoint()
def copy_off(stage: str, private: str = "no"):
    res = copy_off_fn.remote(stage, private); print(json.dumps(res)); sys.exit(res.get("rc", 1))


@app.local_entrypoint()
def upload_proof(stage: str = "T2_sft", owner: str = ""):
    res = upload_proof_fn.remote(stage, owner or os.environ.get("CRATER_HF_OWNER", "")); print(json.dumps(res)); sys.exit(res.get("rc", 1))


@app.local_entrypoint()
def session1(run_id: str = "s1", upload_proof: str = "yes", owner: str = ""):
    """FIRST MODAL SESSION (1 GPU, S0..S3). Run it through tools/modal_session.py (cap, STOP, heartbeat, COST LINE), not directly."""
    res = session1_fn.remote(run_id, upload_proof, owner or os.environ.get("CRATER_HF_OWNER", "")); print("@@RESULT " + json.dumps(res, default=str)); sys.exit(res.get("rc", 1))


@app.local_entrypoint()
def minilineage(run_id: str = "m1", kill_resume: str = "auto", upload_proof: str = "yes", owner: str = "", plan: str = "full"):
    """END-TO-END MINI LINEAGE T2 -> gate -> T4 (kill + resume) + eval slice + upload proof on ONE H100:2 container. Run it through tools/modal_session.py --mode mini (cap, STOP, heartbeat, COST LINE), not directly."""
    res = minilineage_fn.remote(run_id, kill_resume, upload_proof, owner or os.environ.get("CRATER_HF_OWNER", ""), plan); print("@@RESULT " + json.dumps(res, default=str)); sys.exit(res.get("rc", 1))


@app.local_entrypoint()
def evaluate(stage: str, run_id: str = "lineage"): run_stage(stage, run_id)


@app.local_entrypoint()
def upload(src_dir: str, repo: str, confirm: str = "no"):
    res = upload_fn.remote(src_dir, repo, confirm); print(json.dumps(res)); sys.exit(res.get("rc", 1))
