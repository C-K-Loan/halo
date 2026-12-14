#!/usr/bin/env python3
""" analysis (CPU only): (1) wall-rebound grenade questions per family/band (before the change = v2_prev4 rows, after = v2 rows); (2) sensitivity of the answer to fuse +-1 and
power +-1 for rebound grenades vs other grenades vs bazooka (median absolute change in columns; damage: change of the HP sum dmgA+dmgB). Writes results/crater_q_dataset_v2/wall_rebound_analysis.md.
Usage: nice python3 crater_q_build/wall_rebound_analysis.py [--n 400]"""
import argparse, json, os, random, statistics, sys
from collections import Counter
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crater_q import engine as E                         # noqa: E402
from crater_q.data import load_rows                      # noqa: E402
import scenes_src                                        # noqa: E402

FAMS = ("shot_landing", "damage", "hit_column")
BANDS = ("easy", "medium", "hard")


def shot_of(r):
    p = r["params"]
    if r["family"] == "hit_column":
        ref = p["reference"]; return E.TEAM_OF[p["shooter"]], ref["weapon"], ref["angle"], ref["power"], ref.get("fuse")
    return E.TEAM_OF[p["shooter"]], p["weapon"], p["angle"], p["power"], p.get("fuse")


def rebound_of(r):
    sh, w, a, pw, fu = shot_of(r)
    return w == "grenade" and E.grenade_rebounds(r["scene"], sh, a, pw, fu or 3)


def value(sc, fam, sh, w, a, pw, fu):
    s = E.make_state(sc)
    if fam == "damage":
        r = E.shot_with_blast(s, sh, w, a, pw, fu or 3)
        return r["damage"]["A1"] + r["damage"]["B1"]
    x, y, o = E.shot(s, sh, w, a, pw, fu or 3)
    return E.col_of(x, o)


def deltas(sc, fam, sh, w, a, pw, fu):
    """-> {"fuse": [|d|...], "power": [...], "flip": n}  (changes of +-1; 'out' on one side only counts as a flip, not in the median)"""
    base = value(sc, fam, sh, w, a, pw, fu); out = {"fuse": [], "power": [], "flip": 0}
    for kind, vals in (("fuse", [(fu - 1, pw), (fu + 1, pw)] if w == "grenade" else []), ("power", [(fu, pw - 1), (fu, pw + 1)])):
        for f2, p2 in vals:
            if kind == "fuse" and not 1 <= f2 <= 5: continue
            if kind == "power" and not 1 <= p2 <= 100: continue
            v = value(sc, fam, sh, w, a, p2 if kind == "power" else pw, f2 if kind == "fuse" else fu)
            if base == "out" or v == "out":
                out["flip"] += (base != v); continue
            out[kind].append(abs(v - base))
    return out


def random_shots(scs, rng, weapon, want_rebound, n, fam):
    res, tries = [], 0
    while len(res) < n and tries < 400000:
        tries += 1
        sc = rng.choice(scs); sh = rng.randrange(2); w = weapon
        a, pw, fu = rng.randint(10, 170), rng.randint(20, 100), (rng.randint(1, 5) if w == "grenade" else None)
        if w == "grenade" and sc["ammo"][E.IDS[sh]].get("grenade", 0) <= 0: continue
        if w == "grenade" and E.grenade_rebounds(sc, sh, a, pw, fu) != want_rebound: continue
        res.append((sc, sh, w, a, pw, fu))
    return res


def med(xs): return statistics.median(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=400); a = ap.parse_args()
    out = []
    D = os.path.join(ROOT, "results", "crater_q_dataset_v2")
    out.append("# Wall-rebound grenade questions analysis\n\nCPU only. A wall rebound = the grenade runs into the SIDE of a column before exploding (engine `trace`, branch `vx = -0.5 vx`), detected from the trajectory "
               "(horizontal direction reverses; a grenade has no wind, so nothing else reverses it). hit_column: the REFERENCE shot is tested.\n")
    for label, d in (("BEFORE (v2_prev4: every question, rebound found by re-running the engine)", "crater_q_dataset_v2_prev4"), ("AFTER (v2: field `rebound`)", "crater_q_dataset_v2")):
        rows = []
        for n in ("train", "heldout"): rows += load_rows(os.path.join(ROOT, "results", d, n + ".jsonl"))
        out.append(f"## {label}: rebound questions / all questions (train + heldout)\n\n| family | easy | medium | hard | all |\n|---|---|---|---|---|")
        for f in FAMS:
            rs = [r for r in rows if r["family"] == f]; cell = []
            for b in BANDS + (None,):
                x = [r for r in rs if b is None or r["band"] == b]; k = sum((r["rebound"] if "rebound" in r else rebound_of(r)) for r in x)
                cell.append(f"{k}/{len(x)} ({100 * k / max(1, len(x)):.1f}%)")
            out.append(f"| {f} | " + " | ".join(cell) + " |")
        out.append("")
    # sensitivity: groups from the pre-change dataset rows (natural mix), topped up with random shots when a group has < n
    rows = []
    for nme in ("train", "heldout"): rows += load_rows(os.path.join(ROOT, "results", "crater_q_dataset_v2_prev4", nme + ".jsonl"))
    scs = [s for s, _ in scenes_src.load_scenes(limit=80)]
    rng = random.Random(217)
    out.append(f"## Sensitivity: median |change of the answer| for fuse +-1 and power +-1 (sample up to {a.n} per group; groups taken from the v2_prev4 questions, topped up with random shots on the same scenes when fewer exist)\n")
    out.append("Landing families: change in the explosion COLUMN (shot_landing; hit_column = reference shot). damage: change of dmgA+dmgB in HP. `flip` = share of +-1 changes where the shot goes in/out of the map (not in the median).\n")
    out.append("| family | group | n | source | median fuse+-1 | mean fuse+-1 | median power+-1 | mean power+-1 | in/out flips per change |\n|---|---|---|---|---|---|---|---|---|")
    for f in FAMS:
        for grp in ("grenade, wall rebound", "grenade, other", "bazooka"):
            sel = []
            for r in (x for x in rows if x["family"] == f):
                sh, w, ang, pw, fu = shot_of(r)
                if (w == "bazooka") == (grp == "bazooka") and (grp == "bazooka" or rebound_of(r) == (grp == "grenade, wall rebound")):
                    sel.append((r["scene"], sh, w, ang, pw, fu))
            src = f"dataset {min(len(sel), a.n)}"
            rng.shuffle(sel); sel = sel[:a.n]
            if len(sel) < a.n:
                extra = random_shots(scs, rng, "bazooka" if grp == "bazooka" else "grenade", grp == "grenade, wall rebound", a.n - len(sel), f); src += f" + random {len(extra)}"; sel += extra
            fu_, po_, fl, ch = [], [], 0, 0
            for sc, sh, w, ang, pw, fu in sel:
                d = deltas(sc, f, sh, w, ang, pw, fu); fu_ += d["fuse"]; po_ += d["power"]; fl += d["flip"]; ch += len(d["fuse"]) + len(d["power"]) + d["flip"]
            m = lambda xs: f"{statistics.mean(xs):.1f}" if xs else "-"
            out.append(f"| {f} | {grp} | {len(sel)} | {src} | {med(fu_):.1f} | {m(fu_)} | {med(po_):.1f} | {m(po_)} | {fl / max(1, ch):.2f} |")
    open(os.path.join(D, "wall_rebound_analysis.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__": main()
