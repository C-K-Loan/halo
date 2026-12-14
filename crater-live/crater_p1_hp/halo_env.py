"""Halo adapter of crater_p1_hp: crater_p1's environment with HpSeatEpisode as the episode class. Registered (to add, see results/t4c_plan.md) as `crater_p1_hp`."""
from __future__ import annotations
from typing import Any
from crater_p1 import halo_env as H
from crater_p1.halo_env import EP_KEY, STATS_KEY
from halo.environments.episodes.messages import Trajectory
from .core import HpSeatEpisode


class CraterP1HpEnvironment(H.CraterP1SelfPlayEnvironment):
    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        if "episode_slot" not in ctx or ctx.get("update_index") is None:
            raise ValueError("crater_p1_hp needs `episode_slot` and `update_index` in the episode context")
        ep = HpSeatEpisode(self.run_seed, int(ctx["update_index"]), int(ctx["episode_slot"]), cap=self.cap, max_episodes_per_update=self.max_eps,
                           episodes_per_map=self.eps_per_map, valid_starts=self.valid_starts)
        return self._init_trajectory(ep.own_prompt(), context, extra_info={
            EP_KEY: ep, STATS_KEY: ep.stats, "role": ep.seat, "seed": ep.seed, "map_type": ep.map_type, "game_id": ep.game_id, "update_index": ep.update_index, "start_ok": ep.start_ok,
            H.EPISODE_SLICES_KEY: {"map_type": f"T{ep.map_type}", "seat": H.core.SEAT_NAMES[ep.seat]}})

    def rollout_metrics(self, trajectory):
        m = super().rollout_metrics(trajectory)
        st = trajectory.info.get(STATS_KEY)                       # the stats dict survives the episode object (EP_KEY is dropped after the game), so read it from here
        if st is not None and st.get("reward_components"):         # present only once the game has ended
            ep = type("S", (), {"stats": st})
            m["outcome/cap_end"] = float(st["end_kind"] in ("cap", "cap_draw"))
            m["outcome/hp_shaping"] = float(st.get("hp_shaping", 0.0))
            rc = st.get("reward_components") or {}                                  # the four reward parts as metrics (overview reward-part charts match outcome/health/offmap/nodamage)
            m.update({"outcome/reward_outcome": float(rc.get("outcome", 0.0)), "outcome/reward_health": float(rc.get("health", 0.0)), "outcome/reward_offmap": float(rc.get("offmap", 0.0)),
                      "outcome/reward_nodamage": float(rc.get("nodmg", 0.0)), "outcome/offmap_shot_share": float(ep.stats.get("offmap_share", 0.0)), "outcome/nodamage_shot_share": float(ep.stats.get("nodmg_share", 0.0))})
        return m
