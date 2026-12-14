#!/usr/bin/env python3
"""Replace struck maps of the teacher-dataset manifest with fresh valid seeds of the same kind (the preview page builder is not part of this repo). CPU only.
  python3 -m crater15.dataset_replace T1-g03 T4-g07 ...  [--manifest F] [--no-page]     (ids may also be one quoted, space/comma separated string, as the page's copy button gives)
Each struck game gets status 'struck' (kept in the manifest with its seed, listed in `retired`; the seed is never reused); a new game of the same kind is drawn from the next unused
draw counter of that kind's block (same train range, same validity rule), gets the next game number (T1-g11, ...), and replaces it. The manifest is backed up (manifest.json.bakN) first."""
from __future__ import annotations
import argparse, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import dataset_maps as D


def backup(path):
    n = 1
    while os.path.exists(f"{path}.bak{n}"): n += 1
    shutil.copy(path, f"{path}.bak{n}"); return f"{path}.bak{n}"


def replace(m, struck):
    """In-place on manifest dict m. Returns [(old id, new id)]. Raises on unknown/already struck id."""
    by = {g["id"]: g for g in m["games"]}; out = []
    for i in struck:
        if i not in by: raise ValueError(f"unknown game id {i}")
        if by[i]["status"] != "active": raise ValueError(f"{i} is already struck")
    for i in struck:
        old = by[i]; n = D.KIND_N[old["kind_id"]]; kid = old["kind_id"]
        used = {g["terrain_hash"] for g in m["games"] if g["status"] == "active" and g["id"] != i}
        seed, k, s = D.draw_valid(n, m["next_k"][kid], m["failures"], used); m["next_k"][kid] = k
        gi = 1 + max(g["game"] for g in m["games"] if g["kind_id"] == kid)
        new = D.game_record(seed, gi, s); new["replaces"] = i
        old["status"] = "struck"; old["replaced_by"] = new["id"]; m["retired"].append({"id": i, "map_seed": old["map_seed"], "kind_id": kid, "replaced_by": new["id"]})
        m["games"].append(new); m["failures"][kid]["accepted"] = m["failures"][kid].get("accepted", 0) + 1; out.append((i, new["id"])); by[new["id"]] = new
    D.validate_manifest(m); return out


def parse_ids(args): return [x for a in args for x in re.split(r"[\s,]+", a.strip()) if x]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ids", nargs="+"); ap.add_argument("--manifest", default=os.path.join(D.OUT_DIR, "manifest.json"))
    a = ap.parse_args(); ids = parse_ids(a.ids); m = json.load(open(a.manifest)); b = backup(a.manifest)
    pairs = replace(m, ids); json.dump(m, open(a.manifest, "w"), indent=1); print("backup", b)
    for o, n in pairs: print(o, "->", n, next(g["map_seed"] for g in m["games"] if g["id"] == n))


if __name__ == "__main__": main()
