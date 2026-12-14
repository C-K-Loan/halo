#!/usr/bin/env python3
""" export the N1-filtered TeacherSFT set from the FINAL sft.jsonl (CPU only, no model/API call).
N1 is NOT re-implemented: it is compute.row_ok("N1", move) from results/crater15_dataset_filter (unchanged); the per-move numbers (sd, dl, ...)
come from moves_cache.json, which must be REBUILT from the final logs first (`python3 results/crater15_dataset_filter/extract.py`, minutes).
Row <-> move mapping: per game, the winner's sft rows sorted by (ply, round) are the cache moves in order; counts must match or the export refuses.
  python3 -m crater15.export_n1 [--mode sim|alt|both] [--cache FILE] [--allow-stale-cache]
Writes next to each sft.jsonl: sft_n1.jsonl (same rows, meta.row_id added) and sft_n1.manifest.json (counts per type, sha256 of source and output, row ids sha).
sim = results/crater15_dataset (T2 primary), alt = results/crater15_dataset_alt (twin)."""
import sys, os, json, hashlib, argparse, collections
sys.dont_write_bytecode = True
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FD = os.path.join(ROOT, "results", "crater15_dataset_filter"); sys.path.insert(0, FD)
DIRS = {"sim": os.path.join(ROOT, "results", "crater15_dataset"), "alt": os.path.join(ROOT, "results", "crater15_dataset_alt")}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def row_id(mode, meta):
    return f"{mode}:{meta['game']}:r{meta['round']}:{meta['seat']}"


def guard_games(mode, gids, struck, man_path=None):
    """ the ONE unified guard (crater15/seed_guard_unified.check_game: struck list + map level + scene level) on every game that is about to be exported.
    Map level uses the manifest game; scene level uses the stored game record when one exists (the 400 original maps; refill games have none: map level only).
    -> (flagged {gid: [flags]}, n_scene_checked, n_map_only)"""
    sys.path.insert(0, ROOT); from crater15 import seed_guard_unified as U
    man = json.load(open(man_path or U.MANIFESTS[mode])); mg = {g["id"]: g for g in man["games"]}
    stored = U.stored_games_by_seed("simultaneous" if mode == "sim" else "alternating")
    flagged, n_scene, n_map = {}, 0, 0
    for gid in sorted(gids):
        g = mg.get(gid)
        if g is None: flagged[gid] = ["game not in the manifest (cannot check)"]; continue
        rec = stored.get(int(g["map_seed"]))
        f = U.check_game(rec if rec is not None else g, "simultaneous" if mode == "sim" else "alternating", struck=struck)
        if rec is not None: n_scene += 1
        else: n_map += 1
        if f: flagged[gid] = f
    return flagged, n_scene, n_map


def export(mode, src, dst, cache, row_ok, struck=None, guard=True, man_path=None):
    """-> manifest dict. Raises ValueError when a game's rows and cached moves disagree (stale cache).
 games whose map seed is on results/struck_maps.json are SKIPPED (counted in the manifest); the other games go through the unified near-duplicate guard
    (EvalLeak with the flags if any game is flagged: add it to the struck list and re-run)."""
    sys.path.insert(0, ROOT); from crater15 import seed_guard_unified as U
    struck = U.load_struck() if struck is None else struck
    games = {g["id"]: g for g in cache["games"] if g["mode"] == mode}
    rows = [json.loads(l) for l in open(src) if l.strip()]
    by = collections.defaultdict(list); skipped = collections.Counter()
    for r in rows:
        if int(r["meta"]["map_seed"]) in struck: skipped[r["meta"]["game"]] += 1
        else: by[r["meta"]["game"]].append(r)
    gstat = {"struck_games": sorted(skipped), "struck_rows": sum(skipped.values())}
    if guard:
        flagged, n_scene, n_map = guard_games(mode, by, struck, man_path)
        if flagged:
            raise U.SG.EvalLeak(f"{mode}: unified guard flagged {len(flagged)} game(s) not on the struck list: " + "; ".join(f"{g}: {f[0][:150]}" for g, f in list(flagged.items())[:5]))
        gstat.update(guard="seed_guard_unified.check_game (struck + map level + scene level)", scene_level_games=n_scene, map_level_only_games=n_map)
    keep, per_type, dropped = [], collections.Counter(), collections.Counter()
    for gid, rs in by.items():
        g = games.get(gid)
        if g is None: raise ValueError(f"{mode}: game {gid} is in sft.jsonl but not in the moves cache (stale cache: rerun extract.py)")
        rs = sorted(rs, key=lambda r: (r["meta"].get("ply") or 0, r["meta"]["round"]))
        if len(rs) != len(g["moves"]): raise ValueError(f"{mode}: game {gid} has {len(rs)} rows but {len(g['moves'])} cached moves (stale cache)")
        for r, mv in zip(rs, g["moves"]):
            t = r["meta"]["kind_id"]
            if row_ok("N1", mv):
                r = {**r, "meta": {**r["meta"], "row_id": row_id(mode, r["meta"]), "filter": "N1"}}
                keep.append(r); per_type[t] += 1
            else: dropped[t] += 1
    keep.sort(key=lambda r: (int(r["meta"]["kind_id"][1:]), int(r["meta"]["game"].split("-g")[1]), r["meta"].get("ply") or 0, r["meta"]["round"]))
    tmp = dst + ".tmp"
    with open(tmp, "w") as f:
        for r in keep: f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, dst)
    ids = [r["meta"]["row_id"] for r in keep]
    if len(set(ids)) != len(ids): raise ValueError(f"{mode}: duplicate row ids")
    man = {"mode": mode, "filter": "N1 (compute.row_ok)", "source": os.path.relpath(src, ROOT), "source_sha256": sha256_file(src), "source_rows": len(rows),
           "output": os.path.relpath(dst, ROOT), "output_sha256": sha256_file(dst), "rows": len(keep), "dropped": sum(dropped.values()),
           "per_type": {f"T{i}": per_type[f"T{i}"] for i in range(1, 9)}, "dropped_per_type": dict(dropped),
           "row_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(), "games": len(by),
           "sft_steps_3_passes_batch32": -(-len(keep) // 32) * 3, "near_duplicate_guard": gstat}
    json.dump(man, open(dst.replace(".jsonl", ".manifest.json"), "w"), indent=1)
    return man


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="both", choices=["sim", "alt", "both"])
    ap.add_argument("--cache", default=os.path.join(FD, "moves_cache.json")); ap.add_argument("--allow-stale-cache", action="store_true")
    a = ap.parse_args(argv)
    import compute as C
    cache = json.load(open(a.cache))
    for mode in (("sim", "alt") if a.mode == "both" else (a.mode,)):
        src = os.path.join(DIRS[mode], "sft.jsonl")
        man = export(mode, src, os.path.join(DIRS[mode], "sft_n1.jsonl"), cache, C.row_ok)
        print(mode, man["rows"], "rows,", man["dropped"], "dropped,", "steps", man["sft_steps_3_passes_batch32"], man["output_sha256"][:12], man["per_type"])


if __name__ == "__main__": main()
