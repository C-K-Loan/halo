#!/usr/bin/env python3
"""ONE near-duplicate guard for the teacher export (crater15/export_n1.py) and the question set (crater_q_build).. CPU only, read only. Wraps seed_guard.eval_leaks (unchanged).
  check_game(game_record) -> list of flags (empty = clean). Three checks, always all of them:
    1. STRUCK list (results/struck_maps.json): the map seed is struck (excluded on purpose);
    2. MAP level: the round-1 map (round-1 heights + mines + crates + start columns + kind_id) through seed_guard.eval_leaks;
    3. SCENE level: every round's scene exactly as crater_q_build feeds it (crater_q_build/scenes_src.scenes_of_game: mid-game heights, current worm positions, no kind_id,
       so each scene is compared with every eval map as if of the same type) through seed_guard.eval_leaks. A game record without per-round states (a manifest game) gets 1 and 2 only.
  game_record = a stored game (keys seed|map_seed, kind, names, rounds[...heights_before...]; results/crater15_dataset_games/*.json, results/crater15_dataset_alt/matches/*.json)
                or a manifest game (keys map_seed, kind_id, heights, start, mines, crates).
  CLI: python3 -m crater15.seed_guard_unified [--no-scenes]   scans the two teacher manifests (map level) + all stored games (map + scene level), read only; prints flagged maps.
The rule in plain words: results/near_duplicate_rule.md."""
from __future__ import annotations
import json, os, sys
sys.dont_write_bytecode = True
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from crater15 import seed_guard as SG

STRUCK_PATH = os.path.join(ROOT, "results", "struck_maps.json")
MANIFESTS = {"sim": os.path.join(ROOT, "results", "crater15_dataset", "manifest.json"), "alt": os.path.join(ROOT, "results", "crater15_dataset_alt", "manifest.json")}
_EV = {}


def _eval_manifest(path=None):
    p = path or SG.EVAL_MANIFEST
    if p not in _EV: _EV[p] = json.load(open(p))
    return _EV[p]


def load_struck(path=STRUCK_PATH) -> dict:
    """{map_seed: entry}"""
    return {int(e["map_seed"]): e for e in json.load(open(path))["struck"]}


def is_struck(seed, struck=None) -> bool:
    return int(seed) in (struck if struck is not None else load_struck())


def _scenes_src():
    import crater_q_build.scenes_src as S            # the exact scene feed of the question set (ROOT is on sys.path; no package file needed)
    return S


def kind_id_of(seed) -> str: return f"T{(int(seed) - 50_000_000) // 100_000}"


def _round1_map(d) -> dict:
    """Map-level object of a game record (stored game or manifest game)."""
    if "rounds" in d:
        seed = int(d["map_seed"] if "map_seed" in d else d["seed"]); r = d["rounds"][0]; ids = d["names"]
        return {"map_seed": seed, "kind_id": kind_id_of(seed), "heights": [int(v) for v in r["heights_before"]], "mines": [int(v) for v in r["mines_before"]],
                "crates": [int(v) for v in r["crates_before"]], "start": {i: int(x) for i, x in zip(ids, r["start"]["x"])}}
    return d


def check_game(game_record, mode="simultaneous", eval_manifest=None, struck=None, scenes=True) -> list:
    """-> list of flag strings; empty = clean (see module doc)."""
    d = game_record
    seed = int(d["map_seed"] if "map_seed" in d else d["seed"])
    ev = eval_manifest if eval_manifest is not None else _eval_manifest()
    flags = []
    if is_struck(seed, struck): flags.append(f"struck: map {seed} is on the struck list")
    flags += [f"map-level: {f}" for f in SG.eval_leaks(_round1_map(d), ev)]
    if scenes and "rounds" in d:
        for sc in _scenes_src().scenes_of_game(d, mode):
            flags += [f"scene-level round {sc['round']}: {f}" for f in SG.eval_leaks(sc, ev)]
    return flags


_STORED = {}


def stored_games_by_seed(mode) -> dict:
    """{map_seed: stored game record} of the 400 stored games of a mode ('simultaneous' | 'alternating'); read once, cached. Refill games have no stored record (map level only)."""
    if mode not in _STORED:
        S = _scenes_src(); sim, alt = S.game_files(); out = {}
        for f in (sim if mode == "simultaneous" else alt):
            d = json.load(open(f)); out[int(d.get("map_seed", d.get("seed", 0)))] = d
        _STORED[mode] = out
    return _STORED[mode]


def flagged_seeds(games, mode="simultaneous") -> dict:
    """{map_seed: [flags]} over an iterable of game records."""
    out = {}
    for g in games:
        f = check_game(g, mode)
        if f: out[int(g["map_seed"] if "map_seed" in g else g["seed"])] = f
    return out


def scan(scenes=True) -> dict:
    """Read-only scan. -> {"manifest": {mode: {seed: flags}}, "stored_games": {seed: flags}, "n": {...}}."""
    res = {"manifest": {}, "stored_games": {}, "n": {}}
    for mode, p in MANIFESTS.items():
        m = json.load(open(p)); gs = [g for g in m["games"] if g.get("status", "active") != "struck"]
        res["manifest"][mode] = flagged_seeds(gs, mode); res["n"][f"manifest_{mode}"] = len(gs)
    S = _scenes_src(); sim, alt = S.game_files(); n = 0
    for mode, files in (("simultaneous", sim), ("alternating", alt)):
        for f in files:
            d = json.load(open(f)); n += 1
            if not (S.TRAIN_LO <= int(d.get("map_seed", d.get("seed", 0))) <= S.TRAIN_HI): continue
            fl = check_game(d, mode, scenes=scenes)
            if fl: res["stored_games"].setdefault(int(d.get("map_seed", d.get("seed"))), []).extend(fl)
    res["n"]["stored_games"] = n
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--no-scenes", action="store_true"); a = ap.parse_args(argv)
    r = scan(scenes=not a.no_scenes); st = load_struck()
    print("scanned:", r["n"], "| struck list:", sorted(st))
    seeds = sorted(set(s for m in r["manifest"].values() for s in m) | set(r["stored_games"]))
    for s in seeds:
        fl = [f"[manifest {m}] {x}" for m, d in r["manifest"].items() for x in d.get(s, [])] + [f"[stored] {x}" for x in r["stored_games"].get(s, [])]
        print(f"FLAGGED map {s} ({kind_id_of(s)}){' [struck]' if s in st else ' [NOT on the struck list]'}:"); [print("   ", x[:220]) for x in dict.fromkeys(fl)]
    unl = [s for s in seeds if s not in st]
    print("flagged maps:", len(seeds), "| flagged and not struck:", len(unl), unl)
    return r


if __name__ == "__main__": main()
