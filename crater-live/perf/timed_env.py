"""CraterEnvironment with opt-in per-episode timing (needs Halo; test it in the Halo image).

Registered next to the plain env in poc/halo-lab-patches.py as environment_type `crater_timed`. Use in a config:
    environment_type: crater_timed
    environment_kwargs: {perf_dir: /out/perf}        # or env var CRATER_PERF_DIR
What it records per episode (wall clock, so it lines up with Halo's own logs):
  env_reset, env_step, env_grade   time inside our env code
  gen_wait                          gaps between our calls = LLM generation + engine queue + trainer scheduling
  stage_*                           parse_action / best_action / evaluate / apply_action / observe / ... inside the env
Metrics `perf/*_ms` ride along in Halo's normal step log (episode means). One JSON line per episode goes to
<perf_dir>/episodes-<pid>.jsonl with the event timeline (view 1 of dashboard section 5).
"""
import json, os, time

from crater import halo_env as H
from crater.halo_env import CraterEnvironment
from .timing import Acc, release, use, wrap_module

WRAPPED = ("parse_action", "best_action", "evaluate", "apply_action", "combo_points", "observe", "describe_event", "make_bot")
KEY = "crater_perf"


class TimedCraterEnvironment(CraterEnvironment):
    def __init__(self, perf_dir=None, **kwargs):
        super().__init__(**kwargs)
        wrap_module(H, WRAPPED)
        self._perf_dir = perf_dir or os.environ.get("CRATER_PERF_DIR")
        if self._perf_dir:
            os.makedirs(self._perf_dir, exist_ok=True)

    def _timed(self, kind, trajectory, fn):
        acc, token = Acc(), None
        token = use(acc)
        t_wall, t0 = time.time(), time.perf_counter()
        try:
            out = fn()
        finally:
            dur = time.perf_counter() - t0
            release(token)
        traj = out if kind == "reset" else trajectory
        p = traj.info.setdefault(KEY, {"events": [], "stage_s": {}, "calls": {}, "t_first": t_wall, "t_last_end": None})
        if kind != "reset" and p["t_last_end"] is not None:
            p["events"].append(["gen_wait", p["t_last_end"] - p["t_first"], t_wall - p["t_last_end"]])
        p["events"].append(["env_" + kind, t_wall - p["t_first"], dur])
        for k, v in acc.stage.items():
            p["stage_s"][k] = p["stage_s"].get(k, 0.0) + v
            p["calls"][k] = p["calls"].get(k, 0) + acc.calls[k]
        p["t_last_end"] = t_wall + dur
        return out

    def _reset_single(self, prompt, context=None):
        return self._timed("reset", None, lambda: super(TimedCraterEnvironment, self)._reset_single(prompt, context))

    def _step_single(self, trajectory, action, context=None):
        out = self._timed("step", trajectory, lambda: super(TimedCraterEnvironment, self)._step_single(trajectory, action, context))
        return out

    def _grade_episode(self, trajectory, context=None):
        out = self._timed("grade", trajectory, lambda: super(TimedCraterEnvironment, self)._grade_episode(trajectory, context))
        p = trajectory.info.get(KEY)
        if p and self._perf_dir:
            rec = {"pid": os.getpid(), "t_start": p["t_first"], "events": p["events"], "stage_s": p["stage_s"], "calls": p["calls"]}
            with open(os.path.join(self._perf_dir, f"episodes-{os.getpid()}.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
        return out

    def rollout_metrics(self, trajectory):
        m = super().rollout_metrics(trajectory)
        p = trajectory.info.get(KEY)
        if p:
            tot = {}
            for kind, _, dur in p["events"]:
                tot[kind] = tot.get(kind, 0.0) + dur
            for k, v in tot.items():
                m["perf/%s_ms" % k] = 1000 * v
            for k, v in p["stage_s"].items():
                m["perf/stage_%s_ms" % k] = 1000 * v
            ev = p["events"]
            m["perf/episode_wall_ms"] = 1000 * (ev[-1][1] + ev[-1][2]) if ev else 0.0
        return m
