"""ISOLATION of the simultaneous mode. The alternating-turn mode must leave these BYTE-IDENTICAL:
 templates/P1.txt, the simultaneous P1 text rendered by prompt.py/wording.py for 3 fixed states, results/crater15_dataset/manifest.json and the whole results/crater15_dataset/run tree.
Baseline recorded BEFORE any alternating code was written: crater15/tests/alt_isolation_baseline.json  (python3 crater15/tests/test_alt_isolation.py --record  re-records it: do NOT, unless
the author changes the simultaneous mode on purpose). Run: python3 crater15/tests/test_alt_isolation.py   (CPU only, no model call)."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from crater15 import par_sim as P, parse, prompt as Pr, dataset_maps as D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BASE = os.path.join(HERE, "alt_isolation_baseline.json")
P1 = os.path.join(ROOT, "crater15", "templates", "P1.txt")
MANIFEST = os.path.join(ROOT, "results", "crater15_dataset", "manifest.json")
RUN = os.path.join(ROOT, "results", "crater15_dataset", "run")
STATES = [(50100000, 0, []), (50400012, 1, ["walk=3 bazooka angle=60 power=70", "grenade angle=50 power=60 fuse=3"]),
          (50800003, 0, ["bazooka angle=45 power=60", "jump=left bazooka angle=70 power=55", "walk=-4 bazooka angle=50 power=65"])]   # (map seed, seat, scripted answers played by both seats)


def sha(b): return hashlib.sha256(b).hexdigest()


def tree_hash(root):
    h = hashlib.sha256(); n = 0
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f); h.update(os.path.relpath(p, root).encode() + b"\0" + sha(open(p, "rb").read()).encode() + b"\0"); n += 1
    return h.hexdigest(), n


def rendered_states():
    """Simultaneous P1 rendered for 3 fixed states (the map comes from the dataset seed; scripted answers keep it deterministic)."""
    out = []; old = P.new_game; P.new_game = D.forced_new_game
    try:
        for seed, seat, answers in STATES:
            g = P.Game(seed)
            for ans in answers:
                acts = [parse.parse_reply(P.view(g.s, t), "\\boxed{" + ans + "}", grammar="compact") for t in (0, 1)]
                if any(a["invalid"] for a in acts): acts = [parse.parse_reply(P.view(g.s, t), "\\boxed{bazooka angle=45 power=60}", grammar="compact") for t in (0, 1)]
                g.step(acts)
            out.append(sha(Pr.build_prompt(g, seat, P1)[0].encode()))
    finally: P.new_game = old
    return out


def snapshot():
    th, n = tree_hash(RUN)
    return {"P1.txt": sha(open(P1, "rb").read()), "manifest.json": sha(open(MANIFEST, "rb").read()), "run_tree": th, "run_files": n, "p1_rendered_simultaneous": rendered_states()}


def test_simultaneous_mode_untouched():
    base = json.load(open(BASE)); now = snapshot()
    for k in base: assert now[k] == base[k], f"{k} changed: {base[k]} -> {now[k]}"
    assert now["run_files"] > 600


def test_alt_modules_do_not_patch_globals():
    """importing the alternating modules must not change P.new_game / sim rules / wording strings"""
    from crater15 import wording as W
    before = (P.new_game, W.RULES_FULL, W.ROUND, W.ROUND_LINE, W.YOUR_MOVE, W.ANSWER_COMPACT)
    import importlib
    for m in ("alt_config", "alt_sim", "alt_wording", "alt_prompt", "alt_selfplay", "alt_dataset_gen", "alt_export", "alt_rubrics"):
        try: importlib.import_module("crater15." + m)
        except ModuleNotFoundError as e:
            assert m in str(e), e
    assert before == (P.new_game, W.RULES_FULL, W.ROUND, W.ROUND_LINE, W.YOUR_MOVE, W.ANSWER_COMPACT)
    assert snapshot()["p1_rendered_simultaneous"] == json.load(open(BASE))["p1_rendered_simultaneous"]


if __name__ == "__main__":
    if "--record" in sys.argv:
        s = snapshot(); json.dump(s, open(BASE, "w"), indent=1); print("recorded", json.dumps(s, indent=1))
    else:
        test_simultaneous_mode_untouched(); test_alt_modules_do_not_patch_globals(); print("isolation OK (2 tests)")
