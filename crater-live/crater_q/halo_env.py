"""Question-stage environment for Halo's ENVIRONMENT arm (async environmental GRPO, max_turns 1). Zero change to Halo.

One episode = one question: the prompt is the row's `prompt`, the model answers once, the reply is graded by
`crater_q.grader.grade(row, reply) -> {"reward", "parsed", "reason"}`. Reward = that reward (0 or 1; EpisodeGrade needs
[0, 1]); no format bonus. A reply CUT by the output cap (finish_reason length / abort) is reward 0 and is NOT sent to the
grader (the locked rule: cut and unparsable = 0), even if a correct \\boxed{} stands in the fragment. A cut reply is
still a normal, trained episode: it is not marked invalid, so it stays in the group baseline; Halo trains its row under a
negative advantage only (reward 0 is never above the group mean, so that is every row that carries a gradient).
A grader exception marks the episode invalid (left out of the baseline and the loss, counted in outcome/grader_error).

Dataset rows (crater_q train.jsonl): id, family, prompt, answer, scene, tol, map_seed (+ optional band). Config:
  dataset: [.../train.jsonl]    context_fields: [id, family, scene, tol, map_seed]    answer_field: answer
`scene` and `tol` may be JSON objects or JSON strings; use `halo_ready_rows`/`python -m crater_q.halo_env IN OUT` to turn
objects into strings first (the datasets/Arrow loader needs one type per column). The env decodes them again before the grade.

Logging (per update, by Halo's rollout metrics, means over the update's episodes):
  family/<family>/solve_rate, /reward, /count, /truncation_rate, /generation_tokens   (Halo slice, from info["slices"])
  band/<band>/...                                                                      (same, when the row has a band)
  outcome/solve_rate, outcome/correct, outcome/parsed, outcome/cut, outcome/grader_error  (all episodes)
  outcome/correct_<family>, outcome/parsed_<family>, outcome/cut_<family>               (only that family's episodes)
  outcome/correct_group_<family>_<band> (+ parsed, cut) per group, every update; needs `band` in context_fields)
  outcome/correct_rebound, ..._<family>_rebound (+ parsed, cut)                           (only wall-rebound questions, tol.rebound;)
Register (halo-image/registry.py): register_environment("crater_q", lambda c: CraterQEnvironment(**c))
"""
from __future__ import annotations

import importlib
import itertools
import json
import threading
import math
import re
import sys
from typing import Any

from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_keys import (COMPLETED_KEY, CONTEXT_KEY, EPISODE_INVALID_KEY,
                                                     EPISODE_INVALID_REASON_KEY, EPISODE_SLICES_KEY, REWARD_DETAILS_KEY)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

STATS_KEY = "crater_q_stats"
_UID = itertools.count(); _UID_LOCK = threading.Lock()      # per-process episode counter (unique sample ids inside an update; the 8 answers of one question share the question id)
CUT_REASONS = tuple(ENGINE_CUT_FINISH_REASONS) + ("length", "max_tokens")
REQUIRED_KEYS = ("id", "family", "prompt", "answer", "scene", "tol", "map_seed")
CONTEXT_FIELDS = ["id", "family", "scene", "tol", "map_seed", "band"]          # YAML context_fields (prompt and answer are separate)
JSON_COLUMNS = ("scene", "tol")                                        # stored as JSON strings in the Halo-ready file
PROMPT_WRAPPERS = ("none", "base")
DEFAULT_SYSTEM_PROMPT = "Reason step by step, then give your final answer in \\boxed{}."


def _key(text: Any) -> str:
    """A metric-key-safe family or band name (no '/', which would nest the key)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text)) or "unknown"


def _grader():
    """Looked up at call time, so a test (or a hot fix) can swap the module in sys.modules."""
    pkg = __package__ or "crater_q"
    return importlib.import_module(f"{pkg}.grader")


def _decode(value: Any) -> Any:
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def grade_reply(row: dict[str, Any], reply: str, cut: bool) -> dict[str, Any]:
    """The production grade of one reply: {"reward", "parsed", "reason", "cut", "error"}. A cut reply never reaches the grader."""
    if cut:
        return {"reward": 0.0, "parsed": False, "reason": "cut off by the reply cap", "cut": True, "error": False}
    try:
        res = _grader().grade(row, reply if isinstance(reply, str) else "")
        reward = float(res["reward"])
        if not math.isfinite(reward) or not 0.0 <= reward <= 1.0:
            raise ValueError(f"grader reward {res['reward']!r} outside [0, 1]")
        return {"reward": reward, "parsed": bool(res.get("parsed", False)), "reason": str(res.get("reason", "")),
                "cut": False, "error": False}
    except Exception as exc:                                            # a grader bug must not look like a wrong answer
        return {"reward": 0.0, "parsed": False, "reason": f"grader error: {type(exc).__name__}: {exc}", "cut": False,
                "error": True}


class CraterQEnvironment(EnvironmentBase):
    """Single-turn question grading. One instance serves many episodes: all per-episode values live in trajectory.info."""

    DEFAULT_MAX_TURNS = 1
    SHAPING_COMPONENTS = ()
    requires_answer = True                                              # the trainer refuses a dataset without `answer`

    def __init__(self, system_prompt: str | None = DEFAULT_SYSTEM_PROMPT, prompt_wrapper: str = "none", question_keep_bands: str | None = None, **kwargs):
        """system_prompt: the one system turn (None = none). max_turns must stay 1: a second turn would never be asked.
        prompt_wrapper "none" = system turn + user turn (a chat/instruct model). "base" = the BASE-model wrapper of
        the TeacherSFT run (crater15/base_wrapper.py: text = prompt + SEP + reply + EOS, SEP = blank line, "Reply:", newline):
        ONE user message only, the system text folded in front of the question, because the base chat template
        (base_wrapper.CHAT_TEMPLATE_JINJA, given as `chat_template` + `force_chat_template` to the trainer and `--chat-template`
        to the vLLM server) renders ONLY user and assistant turns (a system turn would be dropped silently) and appends SEP itself.
        The env never writes SEP."""
        super().__init__(**kwargs)
        if self.max_turns != 1:
            raise ValueError(f"crater_q is single-turn: max_turns must be 1, got {self.max_turns}")
        if prompt_wrapper not in PROMPT_WRAPPERS:
            raise ValueError(f"prompt_wrapper must be one of {PROMPT_WRAPPERS}, got {prompt_wrapper!r}")
        self.prompt_wrapper = prompt_wrapper
        # ONE-FLAG training-set filter (default OFF = None = all groups). The dataset pre-step (tools/train_stage.sh) already writes only the kept rows; this is the safety net + the log line.
        self.keep_groups = None
        if question_keep_bands:
            from .groups import load_kept
            self.keep_groups = set(load_kept(question_keep_bands))
            print(f"[crater_q] question_keep_bands {question_keep_bands}: kept groups {sorted(self.keep_groups)}", flush=True)
        self.system_prompt = system_prompt or None

    # ---- episode lifecycle ------------------------------------------------------------------
    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        family = _key(ctx.get("family", "unknown"))
        slices = {"family": family}
        if ctx.get("band") not in (None, ""):
            slices["band"] = _key(ctx["band"])
        tol = _decode(ctx.get("tol")) if ctx.get("tol") not in (None, "") else {}
        rebound = bool(tol.get("rebound")) if isinstance(tol, dict) else False      # wall-rebound grenade question (wider tolerance, band hard)
        band = _key(ctx["band"]) if ctx.get("band") not in (None, "") else None
        unkept = False
        if self.keep_groups is not None:       # a row outside the kept groups must never be trained on (the filtered dataset should not contain one)
            unkept = not (("rebound" in self.keep_groups) if rebound else (f"{family}/{ctx.get('band')}" in self.keep_groups))
        stats = {"family": family, "band": band, "rebound": rebound, "unkept": unkept, "reward": 0.0, "parsed": False, "cut": False, "error": False, "reason": ""}
        q_prompt = prompt if isinstance(prompt, str) else json.dumps(prompt)        # the grader sees the question as stored
        system = self.system_prompt
        if self.prompt_wrapper == "base":
            if not isinstance(prompt, str):
                raise ValueError("prompt_wrapper base needs a plain-text prompt (one user message)")
            prompt, system = (f"{system}\n\n{prompt}" if system else prompt), None
        # persample rows (halo persample_rows.STAMPED_KEYS) get the QUESTION id (game_id = "<id>~<n>"), the family|band cell (map_type) and, once graded, outcome 0/1;
        # without these a T6 row is only "e<episode>" and cannot be joined to a question, family or band. Halo reads these three info keys for the table only.
        with _UID_LOCK: uid = next(_UID)
        stamps = {"game_id": f"{ctx.get('id', 'q')}~{uid}", "map_type": f"{family}|{band or '-'}"}
        if isinstance(ctx.get("map_seed"), int): stamps["seed"] = ctx["map_seed"]
        return self._init_trajectory(prompt, context, system_prompt=system,
                                     extra_info={STATS_KEY: stats, EPISODE_SLICES_KEY: slices, "q_prompt": q_prompt, **stamps})

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        step_ctx = context or {}
        ctx = trajectory.info.get(CONTEXT_KEY) or step_ctx
        cut = step_ctx.get("finish_reason") in CUT_REASONS
        row = {k: v for k, v in ctx.items()}
        row["prompt"] = trajectory.info.get("q_prompt")
        for k in JSON_COLUMNS:
            if k in row:
                row[k] = _decode(row[k])
        row["answer"] = _decode(row.get("answer"))
        if trajectory.info[STATS_KEY].get("unkept"):
            trajectory.info[STATS_KEY].update(reward=0.0, parsed=False, cut=cut, error=True, reason="row outside question_keep_bands")
            trajectory.info[COMPLETED_KEY] = not cut
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=cut, info={})
        res = grade_reply(row, action, cut)
        trajectory.info[STATS_KEY].update(reward=res["reward"], parsed=res["parsed"], cut=res["cut"],
                                          error=res["error"], reason=res["reason"][:300])
        trajectory.info[COMPLETED_KEY] = not cut
        trajectory.info["outcome"] = 1.0 if (res["reward"] >= 1.0 and not res["error"]) else 0.0      # persample column only
        # parquet column reward_details = what the grader saw (parsed flag, its reason text = the parsed answer / failure kind, finish reason); the persample table has ids and numbers only
        trajectory.info[REWARD_DETAILS_KEY] = {"crater_q": {"parsed": res["parsed"], "reason": res["reason"][:300], "cut": res["cut"], "error": res["error"], "finish_reason": step_ctx.get("finish_reason")}}
        return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=cut, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        s = trajectory.info[STATS_KEY]
        if s["error"]:
            return self._invalid_grade(trajectory, s["reason"])
        return EpisodeGrade(s["reward"])

    # ---- logging ------------------------------------------------------------------------------
    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        m = super().rollout_metrics(trajectory)
        s = trajectory.info.get(STATS_KEY)
        if not s:
            return m
        correct = 1.0 if s["reward"] >= 1.0 and not s["error"] else 0.0
        fam = s["family"]
        m.update({"outcome/solve_rate": correct, "outcome/correct": correct, "outcome/reward": s["reward"],
                  "outcome/parsed": float(s["parsed"]), "outcome/cut": float(s["cut"]),
                  "outcome/grader_error": float(s["error"]),
                  f"outcome/correct_{fam}": correct, f"outcome/parsed_{fam}": float(s["parsed"]),
                  f"outcome/cut_{fam}": float(s["cut"])})
        # right-rate per group EVERY update (read 'when does a group start to give a signal' from the log). Groups: family_band (all rows of the cell) and rebound (wall-rebound rows, any family)
        if s.get("band"):
            g = f"{fam}_{s['band']}"
            m.update({f"outcome/correct_group_{g}": correct, f"outcome/parsed_group_{g}": float(s["parsed"]), f"outcome/cut_group_{g}": float(s["cut"])})
        if s.get("rebound"):      # logged separately (only the rebound episodes), overall and per family
            m.update({"outcome/correct_rebound": correct, "outcome/parsed_rebound": float(s["parsed"]), "outcome/cut_rebound": float(s["cut"]),
                      f"outcome/correct_{fam}_rebound": correct, f"outcome/parsed_{fam}_rebound": float(s["parsed"]), f"outcome/cut_{fam}_rebound": float(s["cut"])})
        return m


# ---- dataset ------------------------------------------------------------------------------------
def load_question_rows(path: str) -> list[dict[str, Any]]:
    """Read a crater_q JSONL (one object per line), check the required keys and that ids are unique."""
    rows, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED_KEYS if k not in row]
            if missing:
                raise ValueError(f"{path}:{n}: row lacks {missing}")
            if row["id"] in seen:
                raise ValueError(f"{path}:{n}: duplicate id {row['id']!r}")
            seen.add(row["id"])
            rows.append(row)
    return rows


def halo_ready_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows with `scene`, `tol` and a non-string `answer` as JSON strings (one Arrow type per column); sorted keys."""
    out = []
    for row in rows:
        r = dict(row)
        for k in (*JSON_COLUMNS, "answer"):
            if not isinstance(r.get(k), str):
                r[k] = json.dumps(r.get(k), sort_keys=True, separators=(",", ":"))
        for k, v in list(r.items()):          # any other nested column (params, axes) as a JSON string too: one Arrow type per column (params.reference is a dict in one family, a string in another)
            if isinstance(v, (dict, list)):
                r[k] = json.dumps(v, sort_keys=True, separators=(",", ":"))
        out.append(r)
    return out


def write_halo_jsonl(src: str, dst: str) -> int:
    rows = halo_ready_rows(load_question_rows(src))
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


DEFAULT_TRAIN = "results/crater_q_dataset_v2/train.jsonl"           # T6 trains on the FINAL v2 (five families); v1 stays on disk, untouched
DEFAULT_TRAIN_HALO = "results/crater_q_dataset_v2/train.halo.jsonl"

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(write_halo_jsonl(DEFAULT_TRAIN, DEFAULT_TRAIN_HALO), "rows ->", DEFAULT_TRAIN_HALO)
    elif len(sys.argv) != 3:
        sys.exit("usage: python -m crater_q.halo_env [IN.jsonl OUT.jsonl]   (scene/tol/answer as JSON strings for Halo; no arguments = the v2 train file)")
    else:
        print(write_halo_jsonl(sys.argv[1], sys.argv[2]), "rows")
