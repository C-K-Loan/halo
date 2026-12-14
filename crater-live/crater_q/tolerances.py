"""TOLERANCES: the single table of right-if rules. Source: the question-stage design note (private archive) section 3d (DECIDED, the author 12-12), column "Right if".
Change a number here and the generator (tol field of every row) and the grader follow. All game quantities are integers, so no relative (5 percent) rule is used anywhere.
  family          rule            parameters                                                  3d row
  shot_landing    column_within   within=1 column; 'out' must match exactly                    "column within 1, out exact"
  damage          each_within     within=2 hp for each of the two values                       "each value within 2 health points"   (generic brief proposal was 1: 3d wins)
  move_outcome    exact           x and hp both exact                                          "exact"
  reach_column    engine_reach    the actions are RUN in the engine; mover ends alive in exactly the target column (within 0)  29e 3b/3d row 13
  hit_column      engine_hit      the shot is RUN in the engine; impact column within 2        "engine runs it: lands within 2 columns" ('out'/timeout is wrong)
Stubs (not built in this cut-down version, spec rows kept for the full build): ground_after within 1; knock_back column 1 + hp 2; bounces_apex count exact, columns 1;
whole_round positions 1 + hp 2; reach_column and avoid_shot are engine-run goal families."""
from __future__ import annotations

TOLERANCES = {
    "shot_landing": {"rule": "column_within", "within": 1, "out": "exact", "keys": ["x"], "source": "29e 3d row 1/2"},
    "damage":       {"rule": "each_within", "within": 2, "keys": ["dmgA", "dmgB"], "source": "29e 3d row 3"},
    "move_outcome": {"rule": "exact", "within": 0, "keys": ["x", "hp"], "source": "29e 3d row 4"},
    "hit_column":   {"rule": "engine_hit", "within": 2, "source": "29e 3d row 15 (hit a column)"},
    "reach_column": {"rule": "engine_reach", "within": 0, "source": "29e 3b/3d row 13 (reach a column): the worm must END in exactly this column, alive; within-1 not allowed"},
}
STUBS = {  # not built: the generator raises NotImplementedError for these (full build, families 4-9)
    "ground_after": {"rule": "each_within", "within": 1}, "knock_back": {"rule": "mixed", "column_within": 1, "hp_within": 2},
    "bounces_apex": {"rule": "mixed", "count": "exact", "columns_within": 1}, "whole_round": {"rule": "mixed", "position_within": 1, "hp_within": 2},
    "avoid_shot": {"rule": "engine_goal"},
}
FAMILIES = tuple(TOLERANCES)
# v2 3d shares of the five built families (22 / 15 / 12 / 8 / 6 of 63), renormalised: 35 / 24 / 19 / 13 / 9 of 100 (goal-seeking 22 percent). v1 had 38.6/26.3/21.1/14.0.
SHARES_3D = {"shot_landing": 35, "damage": 24, "move_outcome": 19, "hit_column": 13, "reach_column": 9}
KIND = {"shot_landing": "forward", "damage": "forward", "move_outcome": "forward", "hit_column": "goal", "reach_column": "goal"}


REBOUND_WITHIN = {"shot_landing": 3, "damage": 5}   # grenade questions whose grenade hits a wall before exploding (chaotic): wider tolerance; hit_column unchanged (engine-run within 2)


def tol_for(family: str, rebound: bool = False) -> dict:
    """The tol spec stored in each row (a copy, so a row can carry extra goal parameters). rebound=True: wall-rebound grenade question (wider `within`, `rebound` flag)."""
    t = {k: (list(v) if isinstance(v, list) else v) for k, v in TOLERANCES[family].items()}
    if rebound:
        t["rebound"] = True
        if family in REBOUND_WITHIN: t["within"] = REBOUND_WITHIN[family]
    return t


def values_ok(spec: dict, truth: dict, got: dict) -> bool:
    """Compare a parsed answer against the stored truth under `spec` (forward families). Both dicts: key -> int | 'out'."""
    if set(got) != set(truth): return False
    r, w = spec["rule"], spec.get("within", 0)
    for k, t in truth.items():
        g = got[k]
        if t == "out" or g == "out":
            if t != g: return False
        elif r == "exact":
            if g != t: return False
        elif abs(g - t) > w: return False
    return True
