#!/usr/bin/env python3
"""Crater 1.5 teacher dataset -> SFT file. CPU only, NO model call, re-runnable any time (reads finished games only; unfinished ones are counted as pending).
  python3 -m crater15.dataset_export [--out FILE] [--dir RUN_FOLDER[:layout] ...] [--manifest F]
Reads every finished game (summary.json) from the main run folder and the wave folders. KEEP RULE (same as dataset_gen.classify): only the WINNER's accepted moves of a decided game.
Dropped and counted (never exported): draws (cap with equal hp / double kill), games ended by an invalid answer, gave_up, game_cap. Row = the exact request text sent (user message) and the exact
model reply received (assistant message), as chat messages, plus the parsed action and ids in `meta`:
  {"messages": [{"role": "user", "content": <prompt as sent>}, {"role": "assistant", "content": <reply as received>}], "meta": {...}}
Writes (atomically, temp file + rename) results/crater15_dataset/sft.jsonl and sft_counts.json."""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import dataset_gen as G, dataset_maps as D


def export(manifest, dirs, out_path, counts_path=None):
    rows, c = [], {"games_total": 0, "finished": 0, "pending": 0, "kept_games": 0, "dropped": {}, "rows": 0, "by_type": {}, "mismatch": []}
    for g in manifest["games"]:
        if g.get("status") != "active": continue
        c["games_total"] += 1; bt = c["by_type"].setdefault(g["kind_id"], {"finished": 0, "kept": 0, "rows": 0, "dropped": {}})
        sm = where = None
        for od, lay in dirs:
            sm, where = G.find_summary(g, od, lay)
            if sm: break
        if not sm: c["pending"] += 1; continue
        c["finished"] += 1; bt["finished"] += 1
        if not sm["keep"]:
            c["dropped"][sm["why"]] = c["dropped"].get(sm["why"], 0) + 1; bt["dropped"][sm["why"]] = bt["dropped"].get(sm["why"], 0) + 1; continue
        calls = os.path.join(where, "calls.jsonl"); recs = [json.loads(l) for l in open(calls)]
        done = next(r for r in recs if r["kind"] == "match_end" and r.get("status") == "completed")
        rr = G.winner_rows(calls, done["run"], done["end"]["winner"], g)
        if len(rr) != sm["kept_rows"]: c["mismatch"].append(g["id"])
        for r in rr:
            rows.append({"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
                         "meta": {k: r[k] for k in ("game", "kind_id", "map_seed", "round", "seat", "action", "box", "tokens_in", "tokens_out", "split")}})
        c["kept_games"] += 1; bt["kept"] += 1; bt["rows"] += len(rr); c["rows"] += len(rr)
    from crater15 import seed_guard; seed_guard.assert_no_eval_leak([dict(manifest, games=[g for g in manifest["games"] if g.get("status") != "struck"])] + [r["meta"] for r in rows])      # evaluation-leak guard (additive: no output change)
    G.atomic_write(out_path, "".join(json.dumps(r) + "\n" for r in rows))
    G.atomic_json(counts_path or out_path.replace(".jsonl", "_counts.json"), c); return c


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=os.path.join(D.OUT_DIR, "manifest.json")); ap.add_argument("--out", default=os.path.join(D.OUT_DIR, "sft.jsonl"))
    ap.add_argument("--dir", action="append", help="run folder, optionally :kind-seed (default: results/crater15_dataset/run and the wave folders)")
    a = ap.parse_args(argv)
    dirs = [(d.split(":")[0], d.split(":")[1] if ":" in d else "games") for d in a.dir] if a.dir else [(os.path.join(D.OUT_DIR, "run"), "games")] + [(w["dir"], w["layout"]) for w in G.WAVES.values()]
    c = export(json.load(open(a.manifest)), dirs, a.out)
    print(f"finished {c['finished']}/{c['games_total']} (pending {c['pending']}); kept games {c['kept_games']}, rows {c['rows']}; dropped {c['dropped'] or 'none'}; mismatches {c['mismatch'] or 'none'}; -> {a.out}"); return c


if __name__ == "__main__": main()
