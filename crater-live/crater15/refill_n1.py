#!/usr/bin/env python3
""" refill the teacher sets to ~2,180 kept rows AFTER filter N1 (drop a winner move only if its own shot did MORE damage to the shooter than to the enemy; off-map stays in).
CPU only, no model call. N1 itself is NOT re-implemented: it is compute.row_ok('N1', move) from results/crater15_dataset_filter (imported, unchanged).
  python3 -m crater15.refill_n1 count [--recompute]   N1 rows / games per type per mode (reads moves_cache.json; --recompute replays all kept games, minutes)
  python3 -m crater15.refill_n1 plan                  new games per type per mode and paired (= max of the modes, rounded up to an even number so first mover stays 25/25)
  python3 -m crater15.refill_n1 extend --counts T1=18,T4=114 [--apply]   additive new maps in the sim manifest + the alt mirror (dry unless --apply; backups .bak_bN)
"""
import sys, os, json, math, collections, shutil, argparse
sys.dont_write_bytecode = True
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FD = os.path.join(ROOT, "results", "crater15_dataset_filter"); sys.path.insert(0, ROOT); sys.path.insert(0, FD)
import compute as C                                   # N1 = C.row_ok("N1", move)  (unchanged)
TYPES = C.TYPES; TOTAL = 2180; TARGET = math.ceil(TOTAL / 8)      # 273 per type per mode
MODES = ("sim", "alt"); CAP_PCT = 1.06

def count(cache):
    """-> {mode: {type: {"rows": N1 rows, "games": finished kept games with rows or not, "yield": rows per played game}}}; `played` = finished games per type from the cache."""
    out = {m: {t: {"rows": 0, "kept_games": 0} for t in TYPES} for m in MODES}
    for g in cache["games"]:
        o = out[g["mode"]][g["type"]]; o["kept_games"] += 1; o["rows"] += sum(1 for mv in g["moves"] if C.row_ok("N1", mv))
    for m in MODES:
        for t in TYPES:
            pl = cache["finished"][m][t]; o = out[m][t]; o["played"] = pl; o["yield"] = o["rows"] / pl if pl else 0.0
    return out

def need_games(cnt, target=TARGET):
    """-> {mode: {type: games}}: ceil((target - rows) / yield) per type, 0 if at/above target."""
    r = {}
    for m in MODES:
        r[m] = {}
        for t in TYPES:
            o = cnt[m][t]; short = target - o["rows"]
            r[m][t] = 0 if short <= 0 else (math.ceil(short / o["yield"]) if o["yield"] > 0 else None)
    return r

def paired(need):
    """Both modes play the same maps: the larger need per type, rounded up to even (first mover stays balanced). 0 stays 0."""
    out = {}
    for t in TYPES:
        n = max(need[m][t] or 0 for m in MODES); out[t] = n + (n % 2)
    return out

def stop_check(cnt, target=TARGET):
    """Per mode and type: reached (rows >= target); over = rows above target in percent."""
    return {m: {t: {"reached": cnt[m][t]["rows"] >= target, "over_pct": round(100 * (cnt[m][t]["rows"] / target - 1), 1)} for t in TYPES} for m in MODES}

# ---------------------------------------------------------------- manifests
def extend_sim(m, counts, eval_manifest=None):
    """Additive: draw fresh valid TRAIN seeds from each type's next_k; every candidate must pass the eval guard (seed, hash, near-duplicate) AND not be a near-duplicate of any active training map of its type.
    Failing candidates are skipped (counted in failures[type].by_reason) before anything is played. -> (manifest, new records)."""
    from crater15 import dataset_maps as D, seed_guard as SG
    ev = eval_manifest if eval_manifest is not None else json.load(open(SG.EVAL_MANIFEST)); new = []
    for t, n in counts.items():
        if not n: continue
        N = int(t[1:]); act = [g for g in m["games"] if g["kind_id"] == t and g.get("status") != "struck"]; used = {g["terrain_hash"] for g in act}; have = max(g["game"] for g in m["games"] if g["kind_id"] == t); k = m["next_k"][t]; got = 0
        while got < n:
            seed, k, s = D.draw_valid(N, k, m["failures"], used); rec = D.game_record(seed, have + 1, s); why = None
            if SG.eval_leaks([rec], ev): why = "eval_leak"
            else:
                nd = [g["id"] for g in act if SG.near_dup(rec, g)[0]]
                if nd: why = "near_dup_train"
            if why:
                st = m["failures"][t]; st["failed"] += 1; st["by_reason"][why] = st["by_reason"].get(why, 0) + 1; st["failed_seeds"].append(seed); used.add(rec["terrain_hash"]); continue
            have += 1; got += 1; used.add(rec["terrain_hash"]); act.append(rec); m["games"].append(rec); new.append(rec)
            m["failures"][t]["accepted"] = m["failures"][t].get("accepted", 0) + 1
        m["next_k"][t] = k
    D.validate_manifest(m); return m, new

def extend_alt(ma, new):
    """Mirror the new sim records into the alt manifest with first_mover_for(game, type) (same rule as before: alternates with the game number)."""
    from crater15.alt_config import first_mover_for
    from crater15.alt_dataset_gen import FIELDS
    for g in new:
        r = {k: g[k] for k in FIELDS if k in g}; fm = first_mover_for(g["game"], int(g["kind_id"][1:]))
        r.update(mode="alternating", first_mover=fm, first_mover_name="AB"[fm] + "1"); ma["games"].append(r)
    return ma

def balance(ma):
    by = collections.defaultdict(lambda: [0, 0])
    for g in ma["games"]:
        if g.get("status") != "struck": by[g["kind_id"]][g["first_mover"]] += 1
    return dict(by)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("count", "plan", "extend")); ap.add_argument("--recompute", action="store_true"); ap.add_argument("--counts"); ap.add_argument("--apply", action="store_true"); ap.add_argument("--tag", default="b1")
    a = ap.parse_args(); cp = os.path.join(FD, "moves_cache.json")
    if a.cmd != "extend":
        if a.recompute:
            if os.path.exists(cp): shutil.copy(cp, cp + ".bak_" + a.tag)
            import extract; extract.main()
        cnt = count(json.load(open(cp))); nd = need_games(cnt); sc = stop_check(cnt)
        for m in MODES: print(m, "N1 rows", [cnt[m][t]["rows"] for t in TYPES], "sum", sum(cnt[m][t]["rows"] for t in TYPES), "played", [cnt[m][t]["played"] for t in TYPES], "yield", [round(cnt[m][t]["yield"], 2) for t in TYPES], "need", [nd[m][t] for t in TYPES], "over%", [sc[m][t]["over_pct"] for t in TYPES])
        if a.cmd == "plan": p = paired(nd); print("paired new games per type", p, "total", sum(p.values()))
        return
    counts = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.counts.split(",")}
    sp = os.path.join(ROOT, "results", "crater15_dataset", "manifest.json"); ap_ = os.path.join(ROOT, "results", "crater15_dataset_alt", "manifest.json")
    m, new = extend_sim(json.load(open(sp)), counts); ma = extend_alt(json.load(open(ap_)), new)
    from crater15 import alt_dataset_gen as AG; AG.check_manifest(ma)
    per = collections.Counter(g["kind_id"] for g in new); print("new per type", dict(per), "total", len(new)); print("ids", {t: [g["id"] + ":" + str(g["map_seed"]) for g in new if g["kind_id"] == t] for t in per}); print("balance", balance(ma))
    print("rejected candidates per type", {t: {k: v for k, v in m["failures"][t]["by_reason"].items() if k in ("eval_leak", "near_dup_train")} for t in per})
    if a.apply:
        for p, obj in ((sp, m), (ap_, ma)):
            shutil.copy(p, p + ".bak_" + a.tag); json.dump(obj, open(p, "w"), indent=1)
        print("applied (backups .bak_" + a.tag + ")")
    else: print("DRY: nothing written")
if __name__ == "__main__": main()
