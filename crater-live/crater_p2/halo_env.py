"""Halo adapter of crater_p2: crater_p1's environment with P2SeatEpisode, round cap 15 (the only cap of P2b runs). prompts come ONLY from crater_p2.lockprompt (lock file head + observation) and are checked by crater_p2.lockguard per prompt; the lock guard runs at env start, lineage_mode() (bazooka-only + weapon-word tolerance) is entered once at startup and the lock sha256 is in provenance (`lock_provenance`) and in every episode (info + stats). Registered (to add, see results/t5_plan.md) as `crater_p2`."""
from __future__ import annotations
from typing import Any
from crater_p1 import halo_env as H
from crater_p1.halo_env import EP_KEY, STATS_KEY
from halo.environments.episodes.messages import Trajectory
import contextlib
from . import core as P2C, lockprompt as L, lockguard as G, parse_tolerant as PT
from .core import P2SeatEpisode, CAP_ROUNDS


class CraterP2Environment(H.CraterP1SelfPlayEnvironment):
    def __init__(self, cap: int = CAP_ROUNDS, **kw):
        if int(cap) != CAP_ROUNDS:
            raise ValueError(f"crater_p2 plays exactly {CAP_ROUNDS} rounds got cap={cap}")
        G.check_lock_file(P2C.LOCK_PATH or L.DEFAULT_LOCK)              # refuses a missing / modified lock file BEFORE anything else starts
        self.lock_provenance = L.lock_info(P2C.LOCK_PATH)               # {prompt_lock_path, prompt_lock_sha256, prompt_wrapper}: copy into the stage manifest
        self._lineage = contextlib.ExitStack(); self._lineage.enter_context(PT.lineage_mode())     # once per process: bazooka-only engine/parser/bot + weapon-word tolerance
        try: super().__init__(cap=int(cap), **kw)
        except BaseException: self._lineage.close(); raise

    def close_lineage(self):
        """Leave lineage_mode (tests / one-shot tools only; a training process keeps it until exit)."""
        self._lineage.close()

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        if "episode_slot" not in ctx or ctx.get("update_index") is None:
            raise ValueError("crater_p2 needs `episode_slot` and `update_index` in the episode context")
        ep = P2SeatEpisode(self.run_seed, int(ctx["update_index"]), int(ctx["episode_slot"]), cap=self.cap, max_episodes_per_update=self.max_eps,
                           episodes_per_map=self.eps_per_map, valid_starts=self.valid_starts)
        return self._init_trajectory(ep.own_prompt(), context, extra_info={
            EP_KEY: ep, STATS_KEY: ep.stats, "role": ep.seat, "seed": ep.seed, "map_type": ep.map_type, "game_id": ep.game_id, "update_index": ep.update_index, "start_ok": ep.start_ok, "prompt_lock_sha256": self.lock_provenance["prompt_lock_sha256"],
            H.EPISODE_SLICES_KEY: {"map_type": f"T{ep.map_type}", "seat": H.core.SEAT_NAMES[ep.seat]}})

    def rollout_metrics(self, trajectory):
        m = super().rollout_metrics(trajectory)
        st = trajectory.info.get(STATS_KEY)
        if st is not None and st.get("reward_components"):
            rc = st["reward_components"]
            m.update({"outcome/reward_outcome": float(rc.get("outcome", 0.0)), "outcome/reward_invalid": float(rc.get("invalid_penalty", 0.0)),
                      "outcome/invalid_share": float(st.get("invalid_share", 0.0)), "outcome/n_invalid": float(st.get("n_invalid", 0)),
                      "outcome/cap_end": float(bool(st.get("cap_end"))), "outcome/cap_equal": float(bool(st.get("cap_equal"))),
                      "outcome/three_in_row_own": float(st.get("three_in_row") == "own"), "outcome/three_in_row_opp": float(st.get("three_in_row") == "opp")})
        return m
