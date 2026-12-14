#!/usr/bin/env python3
"""Evaluation-leak guard. CPU only. The evaluation set (results/crater15_eval/manifest.json) must never reach a training input.
  assert_no_eval_leak(inputs)  raises EvalLeak if an EVAL seed, an eval map hash, or a near-duplicate of an eval map appears in `inputs`
  training_set_hashes()        {full_hash: id} of the 240 training maps (results/crater15_dataset/manifest.json)
  load_manifests()             (train_manifest, eval_manifest) as dicts
inputs = one or a list of: a path (.json / .jsonl / a directory of those, no recursion above 3 levels), a parsed dict / list, a manifest. The scanner walks every JSON value and checks
  seeds  under keys map_seed, seed, seeds, map_seeds, game_seed (int or list) against the EVAL range;
  hashes under keys terrain_hash, map_hash, full_hash against the eval hashes;
  maps   every list of 120 ints under key `heights` (+ sibling mines / crates / start when present) for exact hash equality and near-duplicates.
Rows that only carry rendered prompt text are covered through their meta.map_seed (SFT rows, kept_rows). Self-play map lists: pass the list of seeds / map dicts, or use assert_selfplay_seeds_ok(seeds).
NEAR-DUPLICATE (same map type = same kind, T1..T8): terrain MAE = mean |h_a[c]-h_b[c]| over the 120 columns;
  near_dup(a, b) = same type AND (MAE <= 1.0  OR  (both worms' starts within 2 columns (by worm id) AND MAE <= 2.0)); exception T7 (cells): the MAE <= 1.0 branch is
  dropped (flat floor with thin walls, half of all training T7 pairs are within 1.0) so T7 needs the same-starts branch; exact full-hash equality counts across types too."""
from __future__ import annotations
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import seed_ranges as R

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TRAIN_MANIFEST = os.path.join(ROOT, "results", "crater15_dataset", "manifest.json")
EVAL_MANIFEST = os.path.join(ROOT, "results", "crater15_eval", "manifest.json")
MAE_NEAR, MAE_NEAR_SAMESTART, START_TOL = 1.0, 2.0, 2
MAE_ALONE_EXEMPT = ("T7",)   # cells = flat floor + thin walls: half of all T7 training pairs have MAE <= 1, so MAE alone says nothing; T7 needs the same-starts branch
SEED_KEYS = {"map_seed", "seed", "seeds", "map_seeds", "game_seed"}
HASH_KEYS = {"terrain_hash", "map_hash", "full_hash"}


class EvalLeak(AssertionError): pass


def terrain_hash(heights):                                            # same as dataset_maps.terrain_hash
    return hashlib.sha1(json.dumps(list(heights)).encode()).hexdigest()[:12]


def full_hash(heights, mines, crates, start):
    """sha256 of terrain + mines + crates + start positions (start = {worm id: column})."""
    d = {"heights": [int(x) for x in heights], "mines": sorted(int(x) for x in mines), "crates": sorted(int(x) for x in crates), "start": {k: int(v) for k, v in sorted(start.items())}}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def mae(a, b): return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def near_dup(a, b):
    """a, b: dicts with kind_id, heights, start. -> (is_near_dup, mae)."""
    m = mae(a["heights"], b["heights"])
    if a["kind_id"] != b["kind_id"]: return False, m
    if m <= MAE_NEAR and a["kind_id"] not in MAE_ALONE_EXEMPT: return True, m
    sa, sb = a.get("start"), b.get("start")
    if sa and sb and set(sa) == set(sb) and all(abs(sa[k] - sb[k]) <= START_TOL for k in sa) and m <= MAE_NEAR_SAMESTART: return True, m
    return False, m


def _maps(m):
    return [g for g in m["games"] if g.get("status", "active") != "struck"]


def load_manifests(train=TRAIN_MANIFEST, eval_=EVAL_MANIFEST):
    return json.load(open(train)), json.load(open(eval_))


def map_full_hash(g): return full_hash(g["heights"], g.get("mines", []), g.get("crates", []), g["start"])


def training_set_hashes(train=None):
    m = train if train is not None else json.load(open(TRAIN_MANIFEST))
    return {map_full_hash(g): g["id"] for g in _maps(m)}


class _Eval:
    def __init__(self, em):
        self.maps = _maps(em); self.seeds = {g["map_seed"] for g in self.maps}
        self.hashes = {g["map_hash"] for g in self.maps}; self.thashes = {g["terrain_hash"] for g in self.maps}


def _is_map_list(v): return isinstance(v, list) and len(v) == 120 and all(isinstance(x, int) and not isinstance(x, bool) for x in v)


def _walk(o, ev, found, where):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in SEED_KEYS:
                for s in (v if isinstance(v, list) else [v]):
                    if isinstance(s, int) and not isinstance(s, bool) and (s in ev.seeds or R.in_range(s, R.EVAL)): found.append(f"{where}: eval-range seed {s} under '{k}'")
            elif k in HASH_KEYS and isinstance(v, str) and (v in ev.hashes or v in ev.thashes): found.append(f"{where}: eval map hash {v[:12]} under '{k}'")
        h = o.get("heights")
        if _is_map_list(h):
            cand = {"kind_id": o.get("kind_id"), "heights": h, "start": o.get("start") if isinstance(o.get("start"), dict) else None}
            if "mines" in o and "crates" in o and cand["start"] and full_hash(h, o["mines"], o["crates"], cand["start"]) in ev.hashes: found.append(f"{where}: exact eval map (full hash)")
            for e in ev.maps:
                c = dict(cand, kind_id=cand["kind_id"] or e["kind_id"])           # unknown type: compare against every eval map as if same type
                nd, m = near_dup(c, e)
                if nd: found.append(f"{where}: near-duplicate of eval map {e['id']} (MAE {m:.2f})"); break
        for k, v in o.items():
            if isinstance(v, (dict, list)) and k != "heights": _walk(v, ev, found, where)
    elif isinstance(o, list):
        for v in o:
            if isinstance(v, (dict, list)): _walk(v, ev, found, where)


def _files(p, depth=0):
    if os.path.isdir(p):
        if depth > 3: return
        for n in sorted(os.listdir(p)): yield from _files(os.path.join(p, n), depth + 1)
    elif p.endswith((".json", ".jsonl")): yield p


def _load(p):
    with open(p) as f:
        if p.endswith(".jsonl"):
            for i, l in enumerate(f):
                l = l.strip()
                if l: yield f"{os.path.basename(p)}:{i + 1}", json.loads(l)
        else: yield os.path.basename(p), json.load(f)


def eval_leaks(inputs, eval_manifest=None):
    """-> list of leak descriptions (empty = clean). inputs: path | dict | list | list of those."""
    ev = _Eval(eval_manifest if eval_manifest is not None else json.load(open(EVAL_MANIFEST)))
    found = []
    for x in (inputs if isinstance(inputs, (list, tuple)) and any(isinstance(i, (str, os.PathLike)) for i in inputs) else [inputs]):
        if isinstance(x, (str, os.PathLike)):
            for p in _files(str(x)):
                for where, o in _load(p):
                    _walk(o, ev, found, where)
                    if len(found) > 50: return found
        else: _walk(x, ev, found, "<object>")
    return found


def assert_no_eval_leak(inputs, eval_manifest=None):
    f = eval_leaks(inputs, eval_manifest)
    if f: raise EvalLeak(f"{len(f)} evaluation leak(s): " + "; ".join(f[:5]))
    return True


def assert_selfplay_seeds_ok(seeds):
    """Self-play map seeds must lie in the SELFPLAY range (hence disjoint from TRAIN_TEACHER and EVAL)."""
    bad = [s for s in seeds if not R.in_range(s, R.SELFPLAY)]
    if bad: raise EvalLeak(f"self-play seeds outside the SELFPLAY range {R.SELFPLAY}: {bad[:5]}")
    return True
