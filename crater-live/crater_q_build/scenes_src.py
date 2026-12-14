"""BUILD-TIME: read the stored teacher games and yield scenes (crater_q scene format 1). Reads files; used by make_golden.py and build_dataset.py, never by the package.
Sources (training-range maps only, 50,100,000..50,899,999): simultaneous games results/crater15_dataset_games/c15-llm-ds-*.json + c15-llm-wave1-*.json (the 400 teacher games),
alternating games results/crater15_dataset_alt/matches/*.json (same 400 maps). Each stored round holds the full round-start state; ammo is rebuilt by counting grenades fired in earlier rounds."""
from __future__ import annotations
import glob, json, os

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TRAIN_LO, TRAIN_HI = 50_100_000, 50_899_999       # = crater15/seed_ranges.TRAIN_TEACHER (checked in build_dataset.py against seed_ranges + seed_guard)
SIM_GLOBS = ("results/crater15_dataset_games/c15-llm-ds-*.json", "results/crater15_dataset_games/c15-llm-wave1-*.json")
ALT_GLOB = "results/crater15_dataset_alt/matches/*.json"


def game_files(root=ROOT):
    sim = sorted(f for g in SIM_GLOBS for f in glob.glob(os.path.join(root, g)))
    alt = sorted(glob.glob(os.path.join(root, ALT_GLOB)))
    return sim, alt


def scenes_of_game(d, mode):
    seed = int(d["map_seed"] if "map_seed" in d else d["seed"])
    if not TRAIN_LO <= seed <= TRAIN_HI: return []
    ids = d["names"]; assert list(ids) == ["A1", "B1"]
    ammo = [3, 3]
    out = []
    for r in d["rounds"]:
        hp = r["start"]["hp"]
        if all(h > 0 for h in hp):
            out.append({"format": 1, "map_seed": seed, "map_type": f"T{(seed - 50_000_000) // 100_000}", "kind": d["kind"], "mode": mode, "round": int(r["round"]),
                        "wind": int(r["wind"]), "heights": [int(v) for v in r["heights_before"]], "mines": [int(v) for v in r["mines_before"]],
                        "crates": [int(v) for v in r["crates_before"]], "start": {i: int(x) for i, x in zip(ids, r["start"]["x"])},
                        "hp": {i: int(h) for i, h in zip(ids, hp)}, "ammo": {i: {"grenade": ammo[t]} for t, i in enumerate(ids)}})
        for t, sh in enumerate(r.get("shots") or []):
            if sh and sh.get("fired") and sh.get("weapon") == "grenade": ammo[t] -= 1
    return out


def load_scenes(root=ROOT, limit=None):
    """-> list of (scene, source_game_id)."""
    sim, alt = game_files(root)
    res = []
    for mode, files in (("simultaneous", sim), ("alternating", alt)):
        for k, f in enumerate(files):
            if limit and k >= limit: break
            d = json.load(open(f))
            for sc in scenes_of_game(d, mode): res.append((sc, d["id"]))
    return res
