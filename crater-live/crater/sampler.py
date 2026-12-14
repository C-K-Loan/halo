"""Position samplers for the shot benchmark and for training data (all opt-in; nothing here changes stored results).

  stratified   fixed counts per stratum over map tags, fixed seed, counts written next to the output
  adaptive     next batch drawn mostly from positions the model scores 30-70% of oracle on
  map pools    easy (flat open duel) -> hills -> hard (cells + must-move), with a step schedule

Axes of a position (axes()): arch (cells|pit|water|crowded|over-the-hill|open|other), dist (near|mid|far),
wind (calm|light|strong), weapons (few|some|many limited weapons in the shooter's bag), must_move, enclosed.
"""
from __future__ import annotations

import json
import random
from multiprocessing import Pool

from .sim import State


def axes(pos: dict) -> dict:
    """Stratification axes of a deep position (one with stored tags/flags)."""
    t, f = pos["tags"], pos["flags"]
    state = pos["state"]
    kind = state["kind"] if isinstance(state, dict) else state.kind
    if kind == "cells":
        arch = "cells"
    elif "shooter-in-pit" in f or "enemy-in-pit" in f:
        arch = "pit"
    elif "water-near-target" in f:
        arch = "water"
    elif "friendly-fire-risk" in f:
        arch = "crowded"
    elif "wall-between" in f:
        arch = "over-the-hill"
    elif "los-clear" in f:
        arch = "open"
    else:
        arch = "other"
    st = state if isinstance(state, State) else State.from_dict(state)
    bag = st.ammo[st.team]
    limited = sum(1 for k, v in bag.items() if k != "teleport" and v > 0)
    return {"arch": arch, "dist": next(x[5:] for x in f if x.startswith("dist:")),
            "wind": next(x[5:] for x in f if x.startswith("wind:")),
            "weapons": "few" if limited <= 1 else "some" if limited <= 3 else "many",
            "must_move": bool(t.get("must_move")), "enclosed": kind == "cells"}


def matches(ax: dict, where: dict) -> bool:
    return all(ax[k] in v if isinstance(v, (list, tuple, set)) else ax[k] == v for k, v in where.items())


# name, where (axis -> value or list), count, generator terrain kind hint (None = the usual mix)
PROBE_V2 = [
    ("cells-enclosed", {"enclosed": True}, 4, "cells"),
    ("must-move", {"must_move": True, "enclosed": False}, 3, None),
    ("open-near-mid", {"arch": "open", "dist": ["near", "mid"]}, 3, None),
    ("over-the-hill", {"arch": "over-the-hill", "enclosed": False, "must_move": False}, 3, None),
    ("far-strong-wind", {"dist": "far", "wind": "strong", "enclosed": False}, 2, None),
    ("pit", {"arch": "pit", "enclosed": False}, 2, None),
    ("water", {"arch": "water", "enclosed": False}, 1, None),
    ("crowded", {"arch": "crowded", "enclosed": False}, 1, None),
    ("few-weapons", {"weapons": "few", "enclosed": False}, 1, None),
]


# suite 5 "aimprobe100": 100 positions, no airstrike in the acting team's bag (so every score is an aiming score)
AIMPROBE_100 = [
    ("cells-enclosed", {"enclosed": True}, 15, "cells"),
    ("must-move", {"must_move": True, "enclosed": False}, 5, None),
    ("open-near-mid", {"arch": "open", "dist": ["near", "mid"]}, 15, None),
    ("open-far", {"arch": "open", "dist": "far"}, 10, None),
    ("over-the-hill", {"arch": "over-the-hill", "enclosed": False, "must_move": False}, 20, None),
    ("far-strong-wind", {"dist": "far", "wind": "strong", "enclosed": False}, 10, None),
    ("pit", {"arch": "pit", "enclosed": False}, 8, None),
    ("water", {"arch": "water", "enclosed": False}, 6, None),
    ("crowded", {"arch": "crowded", "enclosed": False}, 6, None),
    ("few-weapons", {"weapons": "few", "enclosed": False}, 5, None),
]


def build_stratified(spec, suite: int, procs: int = 12, max_candidates: int = 4000, out_path: str | None = None, noair: bool = False) -> list:
    """Positions by stratum: each stratum has its own candidate stream (fixed seed = suite number), so the result
    is deterministic. Writes `<out_path>.strata.json` with wanted vs got counts when out_path is given."""
    from .shots import _position
    out, report = [], {}
    with Pool(procs) as pool:
        for si, (name, where, count, kind) in enumerate(spec):
            got, k = [], 0
            while len(got) < count and k < max_candidates:
                for p in pool.map(_position, [(suite, si * 1000000 + k + i, kind, True, noair) for i in range(24)]):
                    if p and len(got) < count and matches(axes(p), where):
                        p["stratum"] = name
                        p["axes"] = axes(p)
                        got.append(p)
                k += 24
            report[name] = {"want": count, "got": len(got), "candidates": k}
            out += got
    random.Random(suite).shuffle(out)
    if out_path:
        with open(out_path + ".strata.json", "w") as f:
            json.dump({"suite": suite, "strata": report, "axes_counts": axis_counts(out)}, f, indent=1)
    return out


def axis_counts(positions: list) -> dict:
    res = {}
    for p in positions:
        for k, v in (p.get("axes") or axes(p)).items():
            res.setdefault(k, {}).setdefault(str(v), 0)
            res[k][str(v)] += 1
    return res


# ---- adaptive difficulty ---------------------------------------------------------------------------------------
def difficulty(pos: dict) -> dict:
    t = pos["tags"]
    return {"dist": t.get("dist", 0), "wind": abs(t.get("wind", 0)), "wall": t.get("obstacle", 0)}


class AdaptiveSampler:
    """Draw batches from a tagged pool, mostly from positions scoring 30-70% of the oracle.

        s = AdaptiveSampler(pool, seed=1)
        batch, info = s.next_batch(64)          # info["difficulty"] = mean dist / |wind| / wall height of the batch
        s.update({"kind:cells": 0.2, "wind:strong": 0.5})      # per-tag share of oracle after the batch
        # or: s.update_rows([{"id":..., "share":...}, ...])   (rows scored by crater.shots.score)

    A position's expected share is the mean of the tag shares known for its flags; positions with no estimate count as
    in band (they are worth trying). `band_fraction` of each batch comes from the band, the rest from everywhere."""

    def __init__(self, pool: list, seed: int = 0, band=(0.3, 0.7), band_fraction: float = 0.8, decay: float = 0.5):
        self.pool, self.band, self.frac, self.decay = pool, band, band_fraction, decay
        self.rng = random.Random(seed)
        self.tag_share: dict = {}
        self.by_id = {p["id"]: p for p in pool}
        self.steps = []

    def update(self, shares: dict) -> None:
        for tag, v in shares.items():
            old = self.tag_share.get(tag)
            self.tag_share[tag] = v if old is None else self.decay * old + (1 - self.decay) * v

    def update_rows(self, rows: list) -> None:
        acc = {}
        for r in rows:
            p = self.by_id.get(r.get("id"))
            if p:
                for f in p["flags"]:
                    acc.setdefault(f, []).append(r["share"])
        self.update({f: sum(v) / len(v) for f, v in acc.items()})

    def expected(self, pos: dict):
        vals = [self.tag_share[f] for f in pos["flags"] if f in self.tag_share]
        return sum(vals) / len(vals) if vals else None

    def next_batch(self, n: int):
        lo, hi = self.band
        inband = [p for p in self.pool if (e := self.expected(p)) is None or lo <= e <= hi]
        k = min(len(inband), round(n * self.frac)) if inband else 0
        batch = self.rng.sample(inband, k) if k else []
        rest = [p for p in self.pool if p not in batch]
        batch += self.rng.sample(rest, min(n - len(batch), len(rest)))
        self.rng.shuffle(batch)
        d = [difficulty(p) for p in batch]
        info = {"step": len(self.steps), "n": len(batch), "in_band": k,
                "difficulty": {key: round(sum(x[key] for x in d) / len(d), 2) for key in ("dist", "wind", "wall")} if d else {}}
        self.steps.append(info)
        return batch, info


# ---- map pools by complexity ---------------------------------------------------------------------------------
POOLS = {
    "easy": lambda p: "los-clear" in p["flags"] and p["tags"]["kind"] != "cells" and p["tags"].get("obstacle", 9) <= 1
    and not any(x in p["flags"] for x in ("shooter-in-pit", "enemy-in-pit", "water-near-target", "friendly-fire-risk", "must-move")),
    "hills": lambda p: p["tags"]["kind"] == "hills",
    "hard": lambda p: p["tags"]["kind"] == "cells" or bool(p["tags"].get("must_move")),
}
# (from_step, pool): easy first, then hills, then cells + must-move
DEFAULT_SCHEDULE = [(0, "easy"), (100, "hills"), (250, "hard")]


def pool_at(step: int, schedule=DEFAULT_SCHEDULE) -> str:
    cur = schedule[0][1]
    for s, name in schedule:
        if step >= s:
            cur = name
    return cur


def split_pools(positions: list) -> dict:
    """Positions per pool (a position can sit in two, e.g. a hills map that is also must-move)."""
    return {name: [p for p in positions if fn(p)] for name, fn in POOLS.items()}


def build_pool(name: str, n: int, suite: int, procs: int = 12, max_candidates: int = 4000) -> list:
    """n tagged positions for one map-complexity pool (seeded by suite number)."""
    from .shots import _position
    plan = {"easy": [("hills", n)], "hills": [("hills", n)], "hard": [("cells", n - n // 2), (None, n // 2)]}[name]
    out = []
    with Pool(procs) as pool:
        for si, (kind, count) in enumerate(plan):
            got, k = [], 0
            while len(got) < count and k < max_candidates:
                for p in pool.map(_position, [(suite, hash_name(name) + si * 1000000 + k + i, kind, True) for i in range(24)]):
                    if p and len(got) < count and POOLS[name](p):
                        p["pool"] = name
                        p["axes"] = axes(p)
                        got.append(p)
                k += 24
            out += got
    return out


def hash_name(name: str) -> int:
    return {"easy": 10_000_000, "hills": 20_000_000, "hard": 30_000_000}[name]
