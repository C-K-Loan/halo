#!/usr/bin/env python3
"""kept_bands.json from a QA calibration report. BAND level only (no per-question blacklist). Rule (crater_q/groups.py `decide`):
signal of a group = some right answers, >= --min-mixed questions with mixed answers (some right, some wrong), not all right. Ordered easy -> hard per family:
a family is KEPT when at least one band has signal; the WHOLE family is kept as a ramp when its easiest band has signal ('ramp-kept' for bands without signal); otherwise only the bands with signal are
kept; families without signal in any band are dropped; `rebound` is a hard band of its families. Writes kept_bands.json (kept/dropped with reasons, rule, family shares before/after, source report sha).
Nothing reads it unless the author sets environment_kwargs.question_keep_bands in the T6 config (default null = all groups). The held-out set is never filtered.
Usage: python3 tools/make_kept_bands.py --report calibration_report.json --out kept_bands.json [--min-mixed 1] [--train results/crater_q_dataset_v2/train.jsonl]"""
import argparse, hashlib, json, os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from crater_q import groups as G                      # noqa: E402
from crater_q.data import load_rows                   # noqa: E402


def build(report, train_rows, min_mixed=1):
    d = G.decide(report["groups"], min_mixed)
    kept_rows = G.filter_rows(train_rows, d["kept"])
    base = {g: n / len(train_rows) for g, n in G.group_counts(train_rows).items()}
    return {"schema": "kept_bands v1)", "min_mixed": min_mixed, "kept": d["kept"], "dropped": d["dropped"],
            "rule": "family kept if any band has signal; whole family kept as a ramp if its easiest band has signal; else only bands with signal; no signal in any band = dropped; rebound = hard band of its families. signal = right>0, mixed questions >= min_mixed, not all right.",
            "train_rows": len(train_rows), "kept_rows": len(kept_rows), "family_shares_before": G.shares(train_rows), "family_shares_after": G.shares(kept_rows),
            "weights_kept_groups": G.reallocate(base, d["kept"]), "heldout": "unchanged (never filtered)"}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--report", required=True); ap.add_argument("--out", required=True); ap.add_argument("--min-mixed", type=int, default=1)
    ap.add_argument("--train", default=os.path.join(ROOT, "results", "crater_q_dataset_v2", "train.jsonl")); a = ap.parse_args(argv)
    rep = json.load(open(a.report)); kb = build(rep, load_rows(a.train), a.min_mixed)
    kb["source_report"] = os.path.abspath(a.report); kb["source_report_sha256"] = hashlib.sha256(open(a.report, "rb").read()).hexdigest()
    json.dump(kb, open(a.out, "w"), indent=1)
    print(f"kept {sorted(kb['kept'])}\ndropped {sorted(kb['dropped'])}\nrows {kb['kept_rows']}/{kb['train_rows']}; shares {kb['family_shares_before']} -> {kb['family_shares_after']}")
    return 0 if kb["kept_rows"] else 1


if __name__ == "__main__": sys.exit(main())
