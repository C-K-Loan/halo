"""Shared helpers of the crater_q tests (plain functions; no pytest needed). Tests run from crater/tests; the package under test is crater/crater_q."""
import json, os, sys, tempfile
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
BUILD = os.path.join(ROOT, "crater_q_build")
DATASET = os.path.join(ROOT, "results", "crater_q_dataset_v2")
DATASET_V1 = os.path.join(ROOT, "results", "crater_q_dataset_v1")


class Skip(Exception):
    pass


def run_all(g):
    """Tiny runner: python3 tests/test_x.py (pytest also works)."""
    ok = bad = skip = 0
    for name, fn in list(g.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); ok += 1; print("ok  ", name)
            except Skip as e:
                skip += 1; print("SKIP", name, e)
            except Exception as e:
                import traceback; bad += 1; print("FAIL", name, repr(e)); traceback.print_exc()
    print(f"{ok} passed, {bad} failed, {skip} skipped")
    sys.exit(1 if bad else 0)


def scenes(limit=30):
    if BUILD not in sys.path: sys.path.insert(0, BUILD)
    import scenes_src
    return scenes_src.load_scenes(limit=limit)


def rows(name):
    from crater_q.data import load_rows
    p = os.path.join(DATASET, name + ".jsonl")
    if not os.path.exists(p): raise Skip(f"{p} not built")
    return load_rows(p)


_small = {}


def small_dataset():
    """A small deterministic dataset generated in memory (so generator tests do not need the full build)."""
    if "x" not in _small:
        from crater_q import generate as G
        sc = scenes(40)
        tr_seeds, ho_seeds = G.split_maps([(s["map_seed"], s["map_type"]) for s, _ in sc], n_heldout=8, seed=7)
        tr = [(s, g) for s, g in sc if s["map_seed"] in set(tr_seeds)]; ho = [(s, g) for s, g in sc if s["map_seed"] in set(ho_seeds)]
        _small["x"] = (G.generate(tr, 160, 11, "train"), G.generate(ho, 40, 12, "heldout"), tr_seeds, ho_seeds)
    return _small["x"]
