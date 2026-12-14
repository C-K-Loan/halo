"""Halo environment-arm adapter of the P1 SELF-PLAY game (registered as `crater_p1_selfplay`; registry line in crater/halo-image/registry.py).

MECHANISM. Halo has no multi-seat construct: one episode = one conversation = one scalar reward, rollouts of one game would land in different Ray
actors (ray_actors.py:213, round-robin :409-448). So: ONE EPISODE PER SEAT. The episode's own seat is played by Halo's rollout loop (the trained replies, with
token ids); the OTHER seat of every round is the CURRENT POLICY, asked by this env over HTTP on the same vLLM rollout server (`opponent_urls`, same model name,
same chat template, same sampling). Only the own seat trains; the opponent's replies carry no ids. Both seats of a map are episodes of adjacent slots
(episodes_per_map=2): same map, seats swapped, independent games.
Per round a FRESH prompt (crater15 P1 builder) is ONE user message; observation_view returns only the last user message (rewrites_history_in_view, so the
trainer re-renders each reply's prompt exactly as the engine saw it, one row per reply = train_on_sampled_tokens). The base chat template (base_wrapper.CHAT_TEMPLATE_JINJA,
`chat_template` + `force_chat_template`) appends "\\n\\nReply:\\n" after the user text and EOS after the reply; the env never writes the separator.
Reward = the SPIRAL payoff of the own seat (win +1 / draw 0 / loss -1; own invalid reply or cut -1.5, opponent invalid +0.5; both invalid -1.5), UNCHANGED.
REWARD TRANSPORT (exact, identity: slope 1, offset 0): Halo's EpisodeGrade.objective must lie in [0, 1], so the grade is EpisodeGrade(objective=0.0, {"spiral": payoff}); Halo
sums the components (turn_shaping 0 + spiral payoff + objective weight*0 = payoff), so trajectory.total_reward == payoff EXACTLY, no rescale, no extra reward term.
Every reply row of the episode shares it (scale_rewards none, one group = all episodes of the update; advantage = payoff - mean over valid episodes). An opponent HTTP failure invalidates the episode (leaves baseline and loss), it is never a reward.
overlap_opponent: the opponent's request for the next round is started as soon as the round resolves, concurrent with the own generation."""
from __future__ import annotations
import asyncio, itertools, json, os, threading, time
from typing import Any

from halo.environments.environment_base import AsyncEnvironmentBase
from halo.environments.episodes.episode_keys import (COMPLETED_KEY, EPISODE_INVALID_KEY, EPISODE_INVALID_REASON_KEY, EPISODE_SLICES_KEY, REWARD_DETAILS_KEY)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.inference.response import ENGINE_CUT_FINISH_REASONS

from . import _link, core

EP_KEY, TASK_KEY, STATS_KEY = "_ep", "_task", "p1_stats"
OPP_ERROR_KEY = "p1_opponent_error"
CUT_REASONS = tuple(ENGINE_CUT_FINISH_REASONS) + tuple(core.CUT_REASONS)


class OpponentError(RuntimeError):
    pass


class HttpOpponent:
    """The opponent seat = the current policy: one /v1/chat/completions call (ONE user message = the P1 prompt; the server's base chat template adds the separator)."""

    def __init__(self, urls, model, temperature=1.0, top_p=1.0, max_tokens=4096, timeout=900.0, retries=6, base_wait=2.0):
        if not urls:
            raise ValueError("opponent_urls is empty")
        self.urls, self.model, self.t, self.top_p, self.mt = [u.rstrip("/") for u in urls], model, float(temperature), float(top_p), int(max_tokens)
        self.timeout, self.retries, self.base_wait = float(timeout), int(retries), float(base_wait)
        self._rr, self._sessions = itertools.count(), {}

    def payload(self, prompt_text: str) -> dict:
        body = {"messages": [{"role": "user", "content": prompt_text}], "temperature": self.t, "top_p": self.top_p, "max_tokens": self.mt}
        if self.model:
            body["model"] = self.model
        return body

    async def __call__(self, prompt_text: str):
        import aiohttp
        loop = asyncio.get_running_loop()
        sess = self._sessions.get(id(loop))
        if sess is None or sess.closed:
            sess = self._sessions[id(loop)] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                                                    connector=aiohttp.TCPConnector(limit=0, force_close=True))
        last = None
        for attempt in range(self.retries + 1):
            url = self.urls[next(self._rr) % len(self.urls)]
            try:
                async def _go():
                    async with sess.post(f"{url}/v1/chat/completions", json=self.payload(prompt_text)) as resp:
                        if resp.status != 200:
                            body = await resp.text()
                            if 400 <= resp.status < 500 and resp.status not in (408, 409, 425, 429):
                                raise OpponentError(f"opponent request refused: HTTP {resp.status}: {body[:300]}")
                            raise RuntimeError(f"HTTP {resp.status}: {body[:200]}")
                        return await resp.json()
                data = await asyncio.wait_for(_go(), self.timeout)
                ch = data["choices"][0]
                return (ch["message"].get("content") or ""), ch.get("finish_reason")
            except OpponentError:
                raise
            except Exception as e:                       # transport error, 5xx, timeout, a weight-sync pause: retry with backoff
                last = e
                await asyncio.sleep(min(60.0, self.base_wait * 2 ** attempt))
        raise OpponentError(f"opponent request failed {self.retries + 1} times: {type(last).__name__}: {last}")


class CraterP1SelfPlayEnvironment(AsyncEnvironmentBase):
    """One instance serves many concurrent episodes; per-episode state lives in trajectory.info (private `_` keys are dropped by Halo at the end of an episode)."""
    DEFAULT_MAX_TURNS = core.CAP_ROUNDS
    SHAPING_COMPONENTS = ("spiral",)      # Halo's name for an extra reward component; here it is only the transport slot of the payoff (identity)
    rewrites_history_in_view = True

    def __init__(self, run_seed: int = 0, max_episodes_per_update: int = 256, episodes_per_map: int = 2, cap: int = core.CAP_ROUNDS,
                 opponent_urls=None, opponent_model: str | None = None, opponent_temperature: float = 1.0, opponent_top_p: float = 1.0,
                 opponent_max_tokens: int = 4096, opponent_timeout: float = 900.0, opponent_retries: int = 6, overlap_opponent: bool = True,
                 game_log_path: str | None = None, check_pins: bool = True, opponent_fn=None, valid_starts: bool = True, profile_timers: bool = False, **kwargs):
        """opponent_urls / opponent_model: the rollout server(s) and the served model name (= `model_name` of the config). valid_starts: skip self-play maps whose start fails the teacher validity rule (core.resolve_map). opponent_fn: test hook, an async callable
        prompt_text -> (reply_text, finish_reason). game_log_path: append one JSON line per finished episode (seat, seed, type, rounds, reward, update_index, ...)."""
        super().__init__(**kwargs)
        if check_pins:
            _link.check_pins()
        if self.max_turns < cap:
            raise ValueError(f"max_turns {self.max_turns} < cap {cap}: a full match would be cut as truncated")
        if int(episodes_per_map) not in (1, 2) or int(max_episodes_per_update) < 2 or int(max_episodes_per_update) % 2:
            raise ValueError("episodes_per_map must be 1 or 2 and max_episodes_per_update an even number >= 2")
        self.run_seed, self.max_eps, self.eps_per_map, self.cap = int(run_seed), int(max_episodes_per_update), int(episodes_per_map), int(cap)
        self.overlap, self.game_log_path, self.valid_starts = bool(overlap_opponent), game_log_path, bool(valid_starts)
        if opponent_fn is None:
            opponent_fn = HttpOpponent(opponent_urls, opponent_model, opponent_temperature, opponent_top_p, opponent_max_tokens, opponent_timeout, opponent_retries)
        self._opp = opponent_fn
        self.profile_timers = bool(profile_timers)       # OFF by default; ON adds per-episode opponent-call seconds (metric profile/opp_call_s), no effect on rewards or rows
        self._log_lock = threading.Lock()

    # ---- the prompt the engine reads ----------------------------------------------------------------------------------------
    def observation_view(self, messages):
        """Only the last user message: a fresh P1 prompt every round (no chat history)."""
        for m in reversed(list(messages)):
            if m.role == "user":
                return [m]
        return list(messages)

    # ---- episode lifecycle ----------------------------------------------------------------------------------------------------
    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        if "episode_slot" not in ctx or ctx.get("update_index") is None:
            raise ValueError("crater_p1_selfplay needs `episode_slot` and `update_index` in the episode context (the moves_per_update trainer stamps both)")
        ep = core.SeatEpisode(self.run_seed, int(ctx["update_index"]), int(ctx["episode_slot"]), cap=self.cap, max_episodes_per_update=self.max_eps,
                              episodes_per_map=self.eps_per_map, valid_starts=self.valid_starts)
        stats = ep.stats
        return self._init_trajectory(ep.own_prompt(), context, extra_info={
            EP_KEY: ep, STATS_KEY: stats, "role": ep.seat, "seed": ep.seed, "map_type": ep.map_type, "game_id": ep.game_id, "update_index": ep.update_index, "start_ok": ep.start_ok,
            EPISODE_SLICES_KEY: {"map_type": f"T{ep.map_type}", "seat": core.SEAT_NAMES[ep.seat]}})

    async def _reset_single_async(self, prompt, context=None) -> Trajectory:
        traj = self._reset_single(prompt, context)
        self._prefetch(traj)
        return traj

    def _step_single(self, trajectory, action, context=None):
        raise RuntimeError("crater_p1_selfplay is async-only (the opponent is an HTTP call)")

    def _prefetch(self, traj: Trajectory) -> None:
        if not self.overlap:
            return
        task = asyncio.ensure_future(self._call_opp(traj, traj.info[EP_KEY].opp_prompt()))
        task.add_done_callback(lambda t: t.cancelled() or t.exception())      # a never-awaited failure must not warn
        traj.info[TASK_KEY] = task

    def _call_opp(self, traj: Trajectory, prompt_text: str):
        """The opponent request; with profile_timers the call's own duration (HTTP + queue + generation, not the residual await) is summed into traj.info['opp_call_s']."""
        if not self.profile_timers:
            return self._opp(prompt_text)
        async def timed():
            t0 = time.perf_counter()
            try:
                return await self._opp(prompt_text)
            finally:
                traj.info["opp_call_s"] = traj.info.get("opp_call_s", 0.0) + time.perf_counter() - t0
        return timed()

    @staticmethod
    def _drop_task(traj: Trajectory) -> None:
        task = traj.info.pop(TASK_KEY, None)
        if task is not None and not task.done():
            task.cancel()

    def _release_episode(self, episode_id: int) -> None:
        traj = self._trajectories.get(episode_id)
        if traj is not None:
            self._drop_task(traj)

    async def _step_single_async(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        ctx = context or {}
        ep: core.SeatEpisode = trajectory.info[EP_KEY]
        finish = ctx.get("finish_reason")
        text = action if isinstance(action, str) else ""
        task = trajectory.info.pop(TASK_KEY, None)
        opp_text = opp_finish = None
        if ep.own_ok(text, finish):
            try:
                opp_text, opp_finish = await (task if task is not None else self._call_opp(trajectory, ep.opp_prompt()))
            except asyncio.CancelledError:
                raise
            except Exception as exc:                               # the opponent seat failed: no signal, never a reward
                trajectory.info[OPP_ERROR_KEY] = f"{type(exc).__name__}: {exc}"[:300]
                return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        elif task is not None and not task.done():
            task.cancel()
        res = ep.advance(text, finish, opp_text, opp_finish)
        if res["done"]:
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["outcome"] = ep.outcome
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        trajectory.add_message(Message.user(ep.own_prompt()))
        self._prefetch(trajectory)
        return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})

    # ---- grading ------------------------------------------------------------------------------------------------------------
    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        ep: core.SeatEpisode = trajectory.info[EP_KEY]
        self._drop_task(trajectory)
        if OPP_ERROR_KEY in trajectory.info:
            return self._invalid_grade(trajectory, "opponent seat request failed: " + trajectory.info[OPP_ERROR_KEY])
        if not ep.done:
            return self._invalid_grade(trajectory, "match not finished")
        self._log_game(trajectory, ep)
        trajectory.info[REWARD_DETAILS_KEY] = {"p1": {k: ep.stats.get(k) for k in ("end_kind", "invalid_side", "own_invalid_reason", "opp_invalid_reason", "rounds", "own_valid", "own_cut", "dealt", "taken", "own_shots", "own_hits", "self_dmg")}}   # parquet reward_details column
        return EpisodeGrade(0.0, {"spiral": ep.reward})

    def _log_game(self, traj: Trajectory, ep: core.SeatEpisode) -> None:
        if not self.game_log_path:
            return
        rec = {"update_index": ep.update_index, "slot": ep.slot, "game_id": ep.game_id, "game_index": ep.m, "start_ok": ep.start_ok, "candidate": ep.cand, "seat": ep.seat, "seed": ep.seed, "map_type": ep.map_type,
               "reward": ep.reward, "outcome": ep.outcome, "end": ep.stats["end_kind"], "stats": ep.stats, "collect_block": traj.info.get("collect_block")}
        line = json.dumps(rec) + "\n"
        with self._log_lock, open(self.game_log_path, "a") as f:
            f.write(line)
        self._log_opp(ep)

    def _log_opp(self, ep: core.SeatEpisode) -> None:
        """ the opponent's replies of this episode -> <stage dir>/ckpt/opp_replies/actor-<pid>.jsonl, one line per episode (flushed on close). Consumers dedupe by (update_index, slot), last wins
        (a resumed run re-plays updates; the file is append-only like p1_games.jsonl). Never raises, never touches the game, rewards or samples."""
        try:
            if not core.OPP_LOG_ON or os.environ.get("CRATER_OPP_LOG") == "0": return
            d = os.path.join(os.path.dirname(os.path.abspath(self.game_log_path)), "ckpt", "opp_replies")
            os.makedirs(d, exist_ok=True)
            rec = {"update_index": ep.update_index, "slot": ep.slot, "game_id": ep.game_id, "seat": ep.seat, "opp_seat": 1 - ep.seat, "seed": ep.seed, "map_type": ep.map_type, "turns": ep.opp_log}
            with self._log_lock, open(os.path.join(d, f"actor-{os.getpid()}.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
        except Exception: pass

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        for m in reversed(trajectory.messages):
            if m.role == "assistant":
                return m.content
        return None

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        m = super().rollout_metrics(trajectory)
        if self.profile_timers and "opp_call_s" in trajectory.info:
            m["profile/opp_call_s"] = float(trajectory.info["opp_call_s"])
        ep = trajectory.info.get(EP_KEY)
        s = trajectory.info.get(STATS_KEY)
        if s is None or not s["rounds"]:
            return m
        n = s["rounds"]
        done = ep is not None and ep.done or trajectory.info.get("outcome") is not None
        o = trajectory.info.get("outcome")
        m.update({
            "outcome/finished": float(bool(done)), "outcome/win": float(o == 1.0), "outcome/draw": float(o == 0.5), "outcome/loss": float(o == 0.0),
            "outcome/solve_rate": float(o == 1.0),
            "outcome/valid_rate": s["own_valid"] / n, "outcome/truncation_rate": s["own_cut"] / n, "outcome/model_turns": float(n),
            "outcome/own_invalid_end": float(s["invalid_side"] in ("own", "both")), "outcome/opp_invalid_end": float(s["invalid_side"] == "opp"),
            "outcome/damage_dealt": float(s["dealt"]), "outcome/damage_taken": float(s["taken"]),
            "outcome/damage_share": s["dealt"] / (s["dealt"] + s["taken"]) if s["dealt"] + s["taken"] else 0.5,
            "outcome/opp_valid_rate": s["opp_valid"] / s["opp_calls"] if s["opp_calls"] else 1.0,
            "outcome/out_tokens_est": s["own_out_chars"] / 4 / n,
            # shot accounting (see core._shot_stats); the per-map-type / per-seat split of these is done post hoc from p1_games.jsonl (Halo slices only carry episode/* keys)
            "outcome/own_shots": float(s.get("own_shots", 0)), "outcome/own_hits": float(s.get("own_hits", 0)), "outcome/self_dmg": float(s.get("self_dmg", 0)), "outcome/self_dmg_shots": float(s.get("self_dmg_shots", 0)), "outcome/own_direct": float(s.get("own_direct", 0)),
            "outcome/hit_rate": s.get("own_hits", 0) / s["own_shots"] if s.get("own_shots") else 0.0})
        return m
