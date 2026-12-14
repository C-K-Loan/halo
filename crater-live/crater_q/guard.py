"""Stale / modified engine guard. golden.json holds (a) the sha256 of every vendored engine file and (b) deterministic outputs computed with the SOURCE engine
(crater/sim.py + crater15/par_sim.py under rules()) on the dev machine by crater_q_build/make_golden.py. assert_engine_ok() re-hashes the files and re-runs the outputs
and raises EngineMismatch on any difference. It runs at `import crater_q`. A stale or hand-edited copy on a rented host therefore refuses to start instead of grading wrongly."""
from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.join(HERE, "golden.json")
ENGINE_FILES = ("_sim.py", "_par.py", "_parse.py")


class EngineMismatch(RuntimeError):
    pass


def file_hashes(root=HERE) -> dict:
    return {n: hashlib.sha256(open(os.path.join(root, n), "rb").read()).hexdigest() for n in ENGINE_FILES}


def golden_outputs(cases: dict) -> dict:
    """Recompute the golden outputs with the vendored engine (same shape as in golden.json)."""
    from . import engine as E
    out = {"shots": [], "blasts": [], "moves": []}
    for c in cases["shots"]:
        s = E.make_state(c["scene"])
        x, y, o = E.shot(s, c["shooter"], c["weapon"], c["angle"], c["power"], c.get("fuse", 3))
        out["shots"].append([E.col_of(x, o), o, round(x, 6), round(y, 6)])
    for c in cases["blasts"]:
        r = E.shot_with_blast(E.make_state(c["scene"]), c["shooter"], c["weapon"], c["angle"], c["power"], c.get("fuse", 3))
        out["blasts"].append([r["col"], r["damage"], r["x_end"], r["hp_end"]])
    for c in cases["moves"]:
        r = E.move_actions(E.make_state(c["scene"]), c["mover"], [tuple(a) for a in c["actions"]])
        out["moves"].append([r["x"], r["hp"]])
    return json.loads(json.dumps(out))


def assert_engine_ok(golden_path: str = GOLDEN, root: str = HERE) -> bool:
    try:
        g = json.load(open(golden_path))
    except (OSError, ValueError) as e:
        raise EngineMismatch(f"golden.json unreadable: {e}")
    have = file_hashes(root)
    bad = [n for n in ENGINE_FILES if have.get(n) != g["files"].get(n)]
    if bad: raise EngineMismatch(f"vendored engine file(s) differ from golden.json: {bad} (stale or modified copy; regenerate with crater_q_build/vendor_engine.py + make_golden.py on the dev machine)")
    now = golden_outputs(g["cases"])
    if now != g["outputs"]:
        for k in now:
            if now[k] != g["outputs"][k]: raise EngineMismatch(f"golden outputs differ in '{k}': engine behaviour changed")
    return True
