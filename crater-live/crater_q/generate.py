"""Question generator: scenes -> rows. Deterministic from (generator seed, scenes). No file access (the build script supplies scenes and writes files).

SHARES (v2, shot_landing 35, damage 24, move_outcome 19, hit_column 13, reach_column 9 percent (goal 22, forward 78); 6,400 -> 2240 / 1536 / 1216 / 832 / 576 (v1: 38.6/26.3/21.1/14.0 over four families). Band targets per family: 40 / 35 / 25 percent easy / medium / hard.
RULES (every candidate): engine answer; shortcut counterfactuals (families.py); do-nothing / trivial removal; per-family cap: no constant answer (and no scene-baseline such as
'lands at the shooter's feet') is right for more than CONST_CAP (10 percent) of the family; distinctness (no duplicate (scene, family, params), no duplicate prompt text, at most
PER_SCENE_FAMILY questions per scene and family). Stubs for families 4-9 raise NotImplementedError."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict

from .families import BAND_ORDER, BUILDERS
from .tolerances import KIND, SHARES_3D, STUBS

BAND_SHARES = (0.40, 0.35, 0.25)
CONST_CAP = 0.10
BASELINE_CAP = {"zero": 0.03}   # damage 'both 0' (a free guess) at most 3 percent of the family; other baselines use CONST_CAP
PER_SCENE_FAMILY = 2
OUT_CAP, OUT_BAND_CAP = 0.05, 0.08     # shot_landing x=out at most 5 percent of the family and 8 percent of any band
ROUND1_REPEAT = 2           # a round-0 scene is visited this many times per pass (29e wants 60 percent round-1 starts; the natural share is about 15 percent: reported in the manifest)
VISIT_TRIES = 3
MAX_PASSES = 8
ID_PREFIX = "cq2"          # v2 five families; v1 ids were cq1-*


def family_counts(total: int, shares=SHARES_3D) -> dict:
    s = sum(shares.values())
    raw = {f: total * v / s for f, v in shares.items()}
    out = {f: int(r) for f, r in raw.items()}
    for f in sorted(raw, key=lambda f: raw[f] - out[f], reverse=True)[: total - sum(out.values())]: out[f] += 1
    return out


def band_targets(n: int) -> dict:
    t = {b: int(round(n * s)) for b, s in zip(BAND_ORDER, BAND_SHARES)}
    t["medium"] += n - sum(t.values())
    return t


def scene_id(sc) -> str:
    return f"{sc['mode'][:3]}-{sc['map_seed']}-r{sc['round']}"


def split_maps(maps, n_heldout=40, seed=0):
    """maps = [(map_seed, map_type)]. Held-out = n_heldout maps stratified over the map types (n_heldout / n_types each), chosen by a seeded hash. -> (train_seeds, heldout_seeds)."""
    by = defaultdict(list)
    for s, t in sorted(set(maps)): by[t].append(s)
    per = n_heldout // len(by)
    held = []
    for t in sorted(by):
        held += sorted(by[t], key=lambda s: hashlib.sha256(f"{seed}|{s}".encode()).hexdigest())[:per]
    held = set(held)
    return sorted(s for s, _ in set(maps) if s not in held), sorted(held)


def const_cells(family, truth, tol=None):
    """Cells of the 'best constant answer' grid that a truth value falls into (a constant answer in a cell is right for it under the family tolerance)."""
    if family == "shot_landing":
        v = truth["x"]
        w = (tol or {}).get("within", 1)
        return [("x", "out")] if v == "out" else [("x", k) for k in range(v - w, v + w + 1)]
    if family == "damage":
        w = (tol or {}).get("within", 2)
        return [(a, b) for a in range(truth["dmgA"] - w, truth["dmgA"] + w + 1) for b in range(truth["dmgB"] - w, truth["dmgB"] + w + 1)]
    if family == "move_outcome":
        return [(truth["x"], truth["hp"])]
    if family == "reach_column":   # a constant answer (one canned plan) is right for every question whose solution set contains it
        return [("plan", s) for s in truth["solutions"]]
    return []


class _FamilyState:
    def __init__(self, family, n):
        self.family, self.n, self.cap = family, n, max(1, int(CONST_CAP * n))
        self.targets = band_targets(n)
        self.bands, self.rows, self.keys, self.prompts = Counter(), [], set(), set()
        self.cover, self.bcount, self.per_scene = Counter(), Counter(), Counter()
        self.overflow = []; self.out_n = 0; self.out_band = Counter()
        self.stats = Counter()
        self.tested, self.dropped = Counter(), Counter()

    def done(self): return len(self.rows) >= self.n

    def admissible(self, c, sid):
        """-> None if the candidate may be added, else the reject reason."""
        key = (sid, self.family, json.dumps(c["params"], sort_keys=True))
        if key in self.keys: return "duplicate"
        if hashlib.sha256(c["prompt"].encode()).hexdigest() in self.prompts: return "duplicate_prompt"
        if self.per_scene[sid] >= PER_SCENE_FAMILY: return "per_scene_cap"
        if self.family == "shot_landing" and c["truth"]["x"] == "out":
            if self.out_n + 1 > int(OUT_CAP * self.n): return "out_cap"
            if self.out_band[c["band"]] + 1 > int(OUT_BAND_CAP * self.targets[c["band"]]): return "out_band_cap"
        if any(self.bcount[b] + 1 > max(1, int(BASELINE_CAP.get(b, CONST_CAP) * self.n)) for b, v in c["baselines"].items() if v): return "baseline_cap"
        if any(self.cover[cell] + 1 > self.cap for cell in const_cells(self.family, c["truth"], c.get("tol"))): return "const_cap"
        return None

    def add(self, c, sc, sid, src):
        self.keys.add((sid, self.family, json.dumps(c["params"], sort_keys=True)))
        self.prompts.add(hashlib.sha256(c["prompt"].encode()).hexdigest())
        self.per_scene[sid] += 1
        for b, v in c["baselines"].items():
            if v: self.bcount[b] += 1
        for cell in const_cells(self.family, c["truth"], c.get("tol")): self.cover[cell] += 1
        self.bands[c["band"]] += 1
        if self.family == "shot_landing" and c["truth"]["x"] == "out": self.out_n += 1; self.out_band[c["band"]] += 1
        self.rows.append((c, sc, sid, src))


def _row_of(c, sc, sid, src):
    return {"family": c["family"], "kind": KIND[c["family"]], "band": c["band"], "prompt": c["prompt"], "answer": c["answer"], "scene": sc, "tol": c["tol"], "map_seed": sc["map_seed"],
            "round": sc["round"], "source": src, "scene_id": sid, "mode": sc["mode"], "map_type": sc["map_type"], "params": c["params"], "axes": c["axes"], "rebound": bool(c.get("rebound", False))}


def generate(scenes, total, seed, split="train", families=None, shares=None, actor_label="worm_id"):
    """scenes = [(scene, source_game_id)]. -> (rows, stats). rows are shuffled deterministically and numbered cq1-<split>-NNNNN."""
    from . import prompts as PR
    assert actor_label in ("worm_id", "player_letter"), actor_label
    old, PR.ACTOR_LABEL = PR.ACTOR_LABEL, actor_label           # only the question sentences change; answers, params, keys unchanged
    try: return _generate(scenes, total, seed, split, families, shares)
    finally: PR.ACTOR_LABEL = old


def _generate(scenes, total, seed, split, families, shares):
    counts = family_counts(total, shares or SHARES_3D)
    for f in (families or ()):
        if f in STUBS: raise NotImplementedError(f"family {f} is a stub in the cut-down version")
    fams = {f: _FamilyState(f, n) for f, n in counts.items() if families is None or f in families}
    for fam, st in fams.items():
        build = BUILDERS[fam]
        for p in range(MAX_PASSES):
            order = []
            for sc, src in scenes: order += [(sc, src)] * (ROUND1_REPEAT if sc["round"] == 0 else 1)
            random.Random(f"{seed}|{fam}|order|{p}").shuffle(order)
            for sc, src in order:
                if st.done(): break
                sid = scene_id(sc)
                if st.per_scene[sid] >= PER_SCENE_FAMILY: continue
                for t in range(VISIT_TRIES):
                    st.stats["visits"] += 1
                    c = build(sc, random.Random(f"{seed}|{fam}|{sid}|{p}|{t}"))
                    if c is None: st.stats["no_candidate"] += 1; continue
                    st.stats["candidates"] += 1
                    for k, v in (c.get("pool") or {}).items(): st.stats["pool_" + k] += v
                    for fac, same in c["tests"].items():
                        st.tested[fac] += 1; st.dropped[fac] += bool(same)
                    if c["drop"]: st.stats["drop_" + c["drop"]] += 1; continue
                    why = st.admissible(c, sid)
                    if why: st.stats["reject_" + why] += 1; continue
                    if st.bands[c["band"]] >= st.targets[c["band"]]:
                        st.overflow.append((c, sc, sid, src)); st.stats["band_full"] += 1; continue
                    st.add(c, sc, sid, src); st.stats["accepted"] += 1
                    break
            if st.done(): break
        # top up from the overflow (bands that were full) when another band could not reach its quota
        for c, sc, sid, src in st.overflow:
            if st.done(): break
            if st.admissible(c, sid) is None:
                st.add(c, sc, sid, src); st.stats["topup"] += 1
    rows = []
    for fam, st in fams.items():
        for c, sc, sid, src in st.rows:
            rows.append(_row_of(c, sc, sid, src))
    random.Random(f"{seed}|shuffle").shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"{ID_PREFIX}-{split}-{i:05d}"
    stats = {}
    for fam, st in fams.items():
        stats[fam] = {"target": st.n, "got": len(st.rows), "bands": dict(st.bands), "band_targets": st.targets, "counters": dict(st.stats),
                      "factor_tested": dict(st.tested), "factor_dropped": dict(st.dropped), "baseline_counts": dict(st.bcount), "const_cap": st.cap,
                      "max_const_cover": max(st.cover.values()) if st.cover else 0}
    return rows, stats
