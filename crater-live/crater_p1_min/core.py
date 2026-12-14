"""Pure-python core of crater_p1_min (see the package docstring for the reward table). No Halo, no torch."""
from __future__ import annotations
from crater_p1 import core as C

CAP_EQUAL_PENALTY = -0.5        # round cap, equal hp ("cap_draw"), each seat
OFFMAP_W = 0.2                  # reward -= 0.2 * (share of the learner's shots that left the map)
SPIRAL = "spiral"


def min_reward(end: dict, seat: int, shots: int = 0, offmap: int = 0) -> dict:
    """Pure function: -> {"reward", "outcome", "offmap_term", "offmap_share", "shots", "cap_equal"} for the seat from the game.end dict and the own shot counters."""
    kind = end["kind"]
    sh = max(0, int(shots)); share = (offmap / sh) if sh else 0.0
    base = float(end["rewards"][SPIRAL][seat])
    if kind in ("invalid", "double_invalid"):                       # terminal only, no off-map term (share still logged)
        return {"reward": base, "outcome": base, "offmap_term": 0.0, "offmap_share": share, "shots": sh, "cap_equal": 0.0}
    if kind in ("kill", "cap", "double_kill"):
        out, cap_equal = base, 0.0
    elif kind == "cap_draw":
        out, cap_equal = CAP_EQUAL_PENALTY, 1.0
    else:
        raise ValueError(f"unknown end kind {kind!r}")
    term = -OFFMAP_W * share
    return {"reward": float(out + term), "outcome": float(out), "offmap_term": term, "offmap_share": share, "shots": sh, "cap_equal": cap_equal}


class MinSeatEpisode(C.SeatEpisode):
    """SeatEpisode whose final reward is the minimal-change one. Everything else (prompts, parsing, flow, stats, opp logging) is inherited."""

    def _finish(self, own_invalid: bool, opp_invalid: bool) -> float:
        super()._finish(own_invalid, opp_invalid)           # sets done, outcome, end_kind, invalid_side and the ORIGINAL reward
        self.old_reward = self.reward
        st = self.stats; d = min_reward(self.game.end, self.seat, st.get("own_shots", 0), st.get("own_offmap", 0))
        self.reward = d["reward"]
        st.update(min_offmap_term=d["offmap_term"], offmap_share=d["offmap_share"], cap_equal_flag=d["cap_equal"], old_reward=self.old_reward, reward_end_kind=self.game.end["kind"],
                  reward_components={"outcome": d["outcome"], "offmap": d["offmap_term"]})      # logged per game in p1_games.jsonl stats (raw counts: own_shots / own_offmap)
        return self.reward
