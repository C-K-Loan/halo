#!/usr/bin/env python3
"""Pass criteria of the smoke stages (pure functions, CPU-testable). evaluate(stage, metrics) -> {"ok": bool, "checks": [...]}.
A check is {name, ok, hard, value, note}. hard=True and ok=False -> stage FAIL; hard=False and not ok -> WARN only (stage still PASS).
A metric that is missing (None) fails a hard check: the smoke is meant to MEASURE it. Metrics are flat JSON written into <root>/<stage>/metrics.json."""
from __future__ import annotations
import os


def _c(name, ok, value=None, hard=True, note=""):
    return {"name": name, "ok": bool(ok), "hard": hard, "value": value, "note": note}


def _has(v): return v is not None and v != [] and v != {}


def _decreasing(losses, k=5):
    if not losses or len(losses) < 2 * k: return None
    return sum(losses[-k:]) / k < sum(losses[:k]) / k


def evaluate(stage: str, m: dict) -> dict:
    fn = EVAL.get(stage)
    if fn is None: return {"ok": True, "checks": [_c("no criteria", True, hard=False)]}
    checks = fn(m or {})
    return {"ok": all(c["ok"] or not c["hard"] for c in checks), "checks": checks}


def e_L0(m):
    return [_c("cpu tests all pass", m.get("failed", 1) == 0 and m.get("ran", 0) > 0, {"ran": m.get("ran"), "failed": m.get("failed")}),
            _c("crater_q grader tests passed (needed for the question stage)", m.get("crater_q_tests_ok") is True, m.get("crater_q_tests_ok"), hard=False)]


def e_S0(m):
    imp = m.get("imports") or {}
    modal = bool(os.environ.get("CRATER_MODAL"))   # Modal image has no uv (training runs via torchrun) and a different disk: informational there
    out = [_c("nvidia-smi sees a GPU", _has(m.get("gpu_name")), m.get("gpu_name")),
           _c("driver >= 580 (CUDA 13 wheels)", (m.get("driver_major") or 0) >= 580, m.get("driver"), hard=False),
           _c("GPU memory >= 70 GB (H100 80 GB assumed)", (m.get("gpu_mem_gb") or 0) >= 70, m.get("gpu_mem_gb"), hard=False),
           _c("free disk >= 100 GB", (m.get("free_gb") or 0) >= 100, m.get("free_gb"), hard=not modal),
           _c("python/uv present", _has(m.get("python")) and (m.get("uv") is not None or modal), {"python": m.get("python"), "uv": m.get("uv")}),
           _c("torch + CUDA usable", imp.get("torch") is True and m.get("cuda_available") is True, m.get("versions", {}).get("torch")),
           _c("halo trainer imports (sft, grpo environmental, step_batch, moves_per_update, full_state_checkpoint)", imp.get("halo") is True, imp.get("halo_detail")),
           _c("crater_q imports and golden check ok", imp.get("crater_q") is True, imp.get("crater_q_detail")),
           _c("spiral_env imports (selfplay_seeding, selfplay_map)", imp.get("spiral_env") is True, imp.get("spiral_env_detail")),
           _c("vLLM importable in the server venv", imp.get("vllm") is True, m.get("versions", {}).get("vllm")),
           _c("HF cache dir writable, base weights found", m.get("base_weights_ok") is True, m.get("base_weights"))]
    return out


def e_S1(m):
    return [_c("sft rows counted", (m.get("sft_rows") or 0) > 0, m.get("sft_rows")),
           _c("no eval leak in sft.jsonl (seed_guard)", m.get("eval_leak_ok") is True, m.get("eval_leak_detail")),
           _c("SFT rows: last id = EOS (id 2, one per row), prompt masked, marker+reply+EOS trained, none over max_length (check_sft_eos.py)", m.get("sft_eos_ok") is True, m.get("sft_eos_detail"),
              hard=m.get("sft_eos_ok") is not None, note="None = transformers/tokenizer not available on this host: run tools/check_sft_eos.py where they are"),
           _c("self-play seed range guard ok", m.get("selfplay_seed_ok") is True, None),
           _c("dataset checksums written", _has(m.get("sha256")), len(m.get("sha256") or {})),
           _c("preflight.py ok (if present)", m.get("preflight_ok") in (True, None), m.get("preflight_ok"), hard=False,
              note="None = no preflight.py in crater/tools")]


def e_S2(m):
    return [_c("server started + 20 samples generated", (m.get("n_samples") or 0) >= 20, m.get("n_samples")),
           _c("format check gave flags", _has(m.get("flags")), m.get("flags")),
           _c("cut share of 20 samples <= 0.25", (m.get("cut_share") if m.get("cut_share") is not None else 1) <= 0.25, m.get("cut_share"), hard=False,
              note="a Base model rambles; informational"),
           _c("generation speed measured", (m.get("gen_tok_per_s") or 0) > 0, m.get("gen_tok_per_s")),
           _c("server load seconds measured", (m.get("load_s") or 0) > 0, m.get("load_s"))]


def e_S3(m):
    dec = _decreasing(m.get("losses") or [])
    return [_c("20 optimizer steps ran", (m.get("steps") or 0) >= 20, m.get("steps")),
            _c("seconds per step measured", (m.get("sec_per_step_median") or 0) > 0, m.get("sec_per_step_median")),
            _c("tokens/s measured", (m.get("tokens_per_s") or 0) > 0, m.get("tokens_per_s")),
            _c("peak GPU memory measured and < 78 GB", 0 < (m.get("peak_mem_gb") or 0) < 78, m.get("peak_mem_gb")),
            _c("loss decreasing (mean last 5 < mean first 5)", dec is True, dec, note="None = fewer than 10 logged steps (logging_steps must be 1)"),
            _c("loss finite", m.get("loss_finite") is True, m.get("loss_finite")),
            _c("per-sample loss rows written", (m.get("persample_rows") or 0) > 0, m.get("persample_rows")),
            _c("step-10 weights-only checkpoint written", m.get("ckpt10_ok") is True, m.get("ckpt10_files")),
            _c("checkpoint reloaded in vLLM + 5 samples", m.get("reload_ok") is True and (m.get("reload_samples") or 0) >= 5, m.get("reload_flags")),
            _c("save seconds measured", (m.get("save_s") or 0) > 0, m.get("save_s"), hard=False)]


def e_S4(m):
    uis = m.get("update_index") or []
    return [_c("2 updates completed", (m.get("updates") or 0) >= 2, m.get("updates")),
            _c("rollout and training seconds measured separately", _has(m.get("rollout_s")) and _has(m.get("train_s")), {"rollout_s": m.get("rollout_s"), "train_s": m.get("train_s")}),
            _c("update wall seconds measured", _has(m.get("update_s")), m.get("update_s")),
            _c("generated tokens/s measured", (m.get("gen_tok_per_s") or 0) > 0, m.get("gen_tok_per_s")),
            _c("games per update + moves per game", _has(m.get("games_per_update")) and (m.get("moves_per_game") or 0) > 0, m.get("games_per_update")),
            _c("invalid share measured", m.get("invalid_share") is not None, m.get("invalid_share")),
            _c("moves kept == 128 every update", bool(m.get("moves_kept")) and all(x == 128 for x in m["moves_kept"]), m.get("moves_kept")),
            _c("update_index stamped 0,2 (global_step at each collection start: 2 optimizer steps per update)", uis[:2] == [0, 2], uis),
            _c("map seeds unique across both updates (no replay)", m.get("map_seeds_unique") is True, m.get("n_map_seeds")),
            _c("per-sample log written", (m.get("persample_rows") or 0) > 0, m.get("persample_rows")),
            _c("peak GPU memory measured", (m.get("peak_mem_gb") or 0) > 0, m.get("peak_mem_gb")),
            _c("weight sync seconds measured", (m.get("sync_s") is not None), m.get("sync_s"), hard=False),
            _c("full-state checkpoint-4 written (step 4 = update 2)", m.get("fullstate_ok") is True, m.get("fullstate_files"))]


def e_S5(m):
    return [_c("optimizer.pt + rng state present in checkpoint-4", m.get("optimizer_present") is True, m.get("fullstate_files")),
            _c("resume started at global_step 4 (= update 2 done)", m.get("resume_global_step") == 4, m.get("resume_global_step")),
            _c("no warm restart (optimizer state loaded, not reinitialised)", m.get("optimizer_loaded") is True, m.get("optimizer_loaded")),
            _c("final global_step 8 (continuity)", m.get("final_global_step") == 8, m.get("final_global_step")),
            _c("update_index 4,6 after resume (updates 3 and 4)", m.get("update_index") == [4, 6], m.get("update_index")),
            _c("maps after resume are fresh (disjoint from updates 1-2 (stamps 0,2))", m.get("fresh_maps") is True, m.get("overlap")),
            _c("loss continuity (|loss3 - loss2| < 3 x |loss2 - loss1| + 0.5)", m.get("loss_continuity") is True, m.get("losses")),
            _c("full-state save seconds measured", (m.get("full_state_save_s") or 0) > 0, m.get("full_state_save_s"), hard=False)]


def e_S5k(m):   # preempt-style kills + exact resume of the rolling full state
    return [_c("SIGKILL after the first rolling save: that full state verifies", m.get("kill_after_save_ok") is True, m.get("after_kill_steps")),
            _c("exit between write and delete: BOTH full states verified (nothing lost)", m.get("both_verified_after_exit") is True, m.get("after_exit_steps")),
            _c("after the clean finish only the newest full state is left, the old one demoted", m.get("old_demoted_after_finish") is True, m.get("after_finish_steps")),
            _c("demoted checkpoint keeps its weights", m.get("weights_kept_on_demoted") is True),
            _c("final global_step continues to the target", m.get("final_global_step") == 6, m.get("final_global_step")),
            _c("optimizer state restored (no warm restart)", m.get("optimizer_loaded") is True),
            _c("replayed updates draw the SAME map seeds", m.get("seeds_same_on_replayed_updates") is True, m.get("seed_overlap")),
            _c("segments replay at least one update (seed comparison possible)", m.get("seeds_overlap_exists") is True, m.get("update_index_by_segment"), hard=False)]


def e_S6(m):
    return [_c("2 updates completed", (m.get("updates") or 0) >= 2, m.get("updates")),
            _c("one optimizer step of 256 rows per update", m.get("rows_per_step") == 256 and m.get("opt_steps_per_update") == 1, [m.get("rows_per_step"), m.get("opt_steps_per_update")]),
            _c("seconds per update measured", _has(m.get("update_s")), m.get("update_s")),
            _c("rollout / train seconds separately", _has(m.get("rollout_s")) and _has(m.get("train_s")), None, hard=False),
            _c("memory with reference copy measured and < 78 GB", 0 < (m.get("peak_mem_gb") or 0) < 78, m.get("peak_mem_gb")),
            _c("kl_ref at update 1 ~ 0 (< 1e-3)", m.get("kl_update1") is not None and abs(m["kl_update1"]) < 1e-3, m.get("kl_update1")),
            _c("per-family accuracy keys present", len(m.get("family_keys") or []) >= 1, m.get("family_keys")),
            _c("a cut reply logs reward 0 (and negative advantage)", m.get("cut_reply_reward0") is True, m.get("cut_reply_seen"), hard=False,
               note="if no reply was cut in 2 updates the item is UNPROVEN: rerun with rollout_max_tokens 64"),
            _c("masked group share logged (sampling/degenerate_group_frac)", m.get("degenerate_group_frac") is not None, m.get("degenerate_group_frac")),
            _c("persample group = episode // 8", m.get("group_geometry_ok") is True, None)]


def e_S7(m):
    return [_c("40 light games played", (m.get("games") or 0) >= 40, m.get("games")),
            _c("server start seconds measured", (m.get("serve_s") or 0) > 0, m.get("serve_s")),
            _c("games seconds measured", (m.get("games_s") or 0) > 0, m.get("games_s")),
            _c("gate verdict written", m.get("gate") in ("PASS", "FAIL"), m.get("gate"),
               note="a gate FAIL of a 20-step smoke model is not a failure of the smoke"),
            _c("valid share measured", m.get("valid_share") is not None, m.get("valid_share"), hard=False)]


def e_S8(m):
    return [_c("bot or head-to-head timing measured", (m.get("games") or 0) > 0 and (m.get("games_s") or 0) > 0, m.get("games_s"))]


EVAL = {"L0": e_L0, "S0": e_S0, "S1": e_S1, "S2": e_S2, "S3": e_S3, "S4": e_S4, "S5": e_S5, "S5k": e_S5k, "S6": e_S6, "S7": e_S7, "S8": e_S8}
