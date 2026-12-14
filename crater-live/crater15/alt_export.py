#!/usr/bin/env python3
"""Crater 1.5 ALTERNATING-TURN dataset -> SFT file (same row layout as dataset_export, plus mode / mover / ply / first_mover in meta). CPU only, NO model call, re-runnable.
  python3 -m crater15.alt_export [--out FILE] [--dir RUN_FOLDER] [--manifest F] [--mover both|first|second]
KEEP RULE identical to the simultaneous export: only the WINNER's accepted moves of a decided, completed game. Dropped and counted: draws, games ended by an invalid answer, gave_up, game_cap.
`--mover first|second` keeps only the moves of the winner when it moved first / second (the first-mover skew option of the estimate: a first-mover win is partly tempo, second-mover moves
are the minority); default both. Writes (atomically) results/crater15_dataset_alt/sft.jsonl and sft_counts.json; the simultaneous sft.jsonl is never touched."""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import dataset_gen as G, alt_dataset_gen as AG
from crater15.alt_config import CFG


def export(manifest, out_dir, out_path, counts_path=None, mover="both"):
    rows, c = [], {"mode": "alternating", "mover_filter": mover, "games_total": 0, "finished": 0, "pending": 0, "kept_games": 0, "dropped": {}, "rows": 0, "rows_by_mover": {"first": 0, "second": 0}, "by_type": {}, "mismatch": []}
    for g in manifest["games"]:
        if g.get("status") != "active": continue
        c["games_total"] += 1; bt = c["by_type"].setdefault(g["kind_id"], {"finished": 0, "kept": 0, "rows": 0, "dropped": {}, "rows_first": 0, "rows_second": 0})
        sm, where = AG.find_summary(g, out_dir)
        if not sm: c["pending"] += 1; continue
        c["finished"] += 1; bt["finished"] += 1
        if not sm["keep"]:
            c["dropped"][sm["why"]] = c["dropped"].get(sm["why"], 0) + 1; bt["dropped"][sm["why"]] = bt["dropped"].get(sm["why"], 0) + 1; continue
        calls = os.path.join(where, "calls.jsonl"); recs = [json.loads(l) for l in open(calls)]
        done = next(r for r in recs if r["kind"] == "match_end" and r.get("status") == "completed")
        rr = AG.winner_rows_alt(calls, done["run"], done["end"]["winner"], g)
        if len(rr) != sm["kept_rows"]: c["mismatch"].append(g["id"])
        rr = [r for r in rr if mover == "both" or r["mover"] == mover]
        for r in rr:
            rows.append({"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}],
                         "meta": {k: r[k] for k in ("game", "kind_id", "map_seed", "round", "seat", "action", "box", "tokens_in", "tokens_out", "split", "mode", "mover", "ply", "first_mover")}})
            c["rows_by_mover"][r["mover"]] += 1; bt["rows_" + r["mover"]] += 1
        c["kept_games"] += 1; bt["kept"] += 1; bt["rows"] += len(rr); c["rows"] += len(rr)
    G.atomic_write(out_path, "".join(json.dumps(r) + "\n" for r in rows)); G.atomic_json(counts_path or out_path.replace(".jsonl", "_counts.json"), c); return c


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=CFG.manifest); ap.add_argument("--out", default=os.path.join(CFG.out_dir, "sft.jsonl")); ap.add_argument("--dir", default=CFG.run_dir)
    ap.add_argument("--mover", choices=("both", "first", "second"), default="both"); a = ap.parse_args(argv)
    c = export(AG.load_manifest(a.manifest), a.dir, a.out, mover=a.mover)
    print(f"finished {c['finished']}/{c['games_total']} (pending {c['pending']}); kept games {c['kept_games']}, rows {c['rows']} (first mover {c['rows_by_mover']['first']}, second {c['rows_by_mover']['second']}); "
          f"dropped {c['dropped'] or 'none'}; mismatches {c['mismatch'] or 'none'}; -> {a.out}"); return c


if __name__ == "__main__": main()
