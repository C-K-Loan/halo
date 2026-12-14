#!/usr/bin/env python3
"""BUILD-TIME: write crater_q/golden.json = sha256 of the vendored engine files + deterministic outputs computed with the SOURCE engine (crater/sim.py, crater15/par_sim.py,
through their own glue, NOT crater_q.engine). Needs the source tree (dev machine). Run after vendor_engine.py. CPU only."""
import json, os, sys, types
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater import sim as S                      # noqa: E402  (source engine)
from crater15 import par_sim as PS               # noqa: E402
import scenes_src                                # noqa: E402

# load crater_q.guard without running crater_q/__init__ (which would need the golden file we are about to write)
pkg = types.ModuleType("crater_q"); pkg.__path__ = [os.path.join(ROOT, "crater_q")]; sys.modules["crater_q"] = pkg
from crater_q import guard as G                  # noqa: E402


def src_state(sc):
    ids = ("A1", "B1")
    worms = [S.Worm(i, t, sc["start"][i], sc["hp"][i]) for t, i in enumerate(ids)]
    ammo = [{"grenade": sc["ammo"][i]["grenade"]} for i in ids]
    return S.State(sc["map_seed"], list(sc["heights"]), worms, 2 * sc["round"], [0, 0], ammo, [], 10 ** 6, S.GRAV, [], list(sc["mines"]), list(sc["crates"]), [], sc["kind"])


def src_outputs(cases):
    out = {"shots": [], "blasts": [], "moves": []}
    with PS.rules():
        for c in cases["shots"]:
            s = src_state(c["scene"]); assert s.wind == c["scene"]["wind"]
            x, y, o = S.fly(s, s.worms[c["shooter"]], c["angle"], c["power"], c["weapon"], c.get("fuse", 3))
            col = "out" if o in ("out", "timeout") else max(0, min(119, int(x)))
            out["shots"].append([col, o, round(x, 6), round(y, 6)])
        for c in cases["blasts"]:
            s = src_state(c["scene"])
            x, y, o = S.fly(s, s.worms[c["shooter"]], c["angle"], c["power"], c["weapon"], c.get("fuse", 3)); ev = PS._ev()
            if o in ("ground", "worm", "fuse"): PS.blast_waves(s, [(x, y, c["weapon"], 0)], ev)
            col = "out" if o in ("out", "timeout") else max(0, min(119, int(x)))
            out["blasts"].append([col, {i: ev["damage"].get(i, 0) for i in ("A1", "B1")}, {w.id: w.x for w in s.worms}, {w.id: w.hp for w in s.worms}])
        for c in cases["moves"]:
            s = src_state(c["scene"]); ev = PS._ev(); t = c["mover"]
            for kind, arg in c["actions"]:
                if kind == "walk" and arg == 0: continue
                if not s.worms[t].alive: break
                mv = [None, None]; mv[t] = (kind, arg); info = [None, None]
                PS.run_moves(s, mv, ev, info); PS.trip_mines(s, ev)
            out["moves"].append([s.worms[t].x, s.worms[t].hp])
    return json.loads(json.dumps(out))


def main():
    sc = scenes_src.load_scenes(limit=12)
    pick = [s for s, _ in sc if s["round"] == 0][:2] + [s for s, _ in sc if s["round"] == 3][:1]
    a, b, c = pick
    cases = {"shots": [{"scene": a, "shooter": 0, "weapon": "bazooka", "angle": 55, "power": 70}, {"scene": a, "shooter": 1, "weapon": "bazooka", "angle": 130, "power": 85},
                       {"scene": b, "shooter": 0, "weapon": "grenade", "angle": 40, "power": 60, "fuse": 3}, {"scene": c, "shooter": 1, "weapon": "grenade", "angle": 100, "power": 75, "fuse": 4},
                       {"scene": c, "shooter": 0, "weapon": "bazooka", "angle": 20, "power": 100}],
             "blasts": [{"scene": a, "shooter": 0, "weapon": "bazooka", "angle": 55, "power": 70}, {"scene": b, "shooter": 1, "weapon": "grenade", "angle": 120, "power": 50, "fuse": 2},
                        {"scene": c, "shooter": 0, "weapon": "bazooka", "angle": 60, "power": 60}],
             "moves": [{"scene": a, "mover": 0, "actions": [["walk", -9], ["jump", 1]]}, {"scene": b, "mover": 1, "actions": [["jump", -1], ["walk", 12]]}, {"scene": c, "mover": 0, "actions": [["walk", 7]]}]}
    outputs = src_outputs(cases)
    vend = G.golden_outputs(cases)
    assert vend == outputs, ("vendored engine != source engine", vend, outputs)
    g = {"note": "sha256 of the vendored engine files + outputs of the SOURCE engine (make_golden.py)", "files": G.file_hashes(), "cases": cases, "outputs": outputs}
    json.dump(g, open(os.path.join(ROOT, "crater_q", "golden.json"), "w"), sort_keys=True)
    print("golden written", {k: v[:12] for k, v in g["files"].items()}, outputs["shots"], outputs["blasts"][0], outputs["moves"])


if __name__ == "__main__": main()
