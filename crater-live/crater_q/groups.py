"""Question GROUPS and the band-level keep filter. Pure python, no halo import.
Groups = `family/band` cells (5 families x easy/medium/hard) plus `rebound` (wall-rebound grenade questions; they also sit in the hard cells of shot_landing, damage, hit_column).
`kept_bands.json` (written by tools/make_kept_bands.py from a calibration report) lists the kept groups. A row is kept iff: (not rebound and its family/band cell is kept) or (rebound and `rebound` is kept).
The T6 filter is OFF unless the config sets environment_kwargs.question_keep_bands (a path); the HELD-OUT set is never filtered (assert_heldout_unchanged). Family shares of the kept rows are the
original shares renormalised proportionally (`shares`, `reallocate`)."""
from __future__ import annotations
import json
from collections import Counter

FAMILIES = ("shot_landing", "damage", "move_outcome", "hit_column", "reach_column")
BANDS = ("easy", "medium", "hard")
GROUPS = [f"{f}/{b}" for f in FAMILIES for b in BANDS] + ["rebound"]
REBOUND_FAMILIES = ("shot_landing", "damage", "hit_column")


def cell(row) -> str: return f"{row['family']}/{row['band']}"


def is_rebound(row) -> bool:
    if "rebound" in row: return bool(row["rebound"])
    t = row.get("tol")
    return bool(isinstance(t, dict) and t.get("rebound"))


def has_signal(st: dict, min_mixed: int = 1) -> bool:
    """A group gives a learning signal: some right answers, at least `min_mixed` questions with mixed answers, and not all answers right."""
    return bool(st and st.get("answers") and st["right"] > 0 and st["right"] < st["answers"] and (st.get("mixed_questions") or 0) >= min_mixed)


def decide(report_groups: dict, min_mixed: int = 1) -> dict:
    """calibration_report['groups'] -> {"kept": {group: reason}, "dropped": {group: reason}}. Ordered easy -> hard per family.
    A family is kept when at least one band has signal. The whole family is kept as a RAMP when its easiest band has signal ('ramp-kept' for the bands without signal); otherwise only the bands with signal
    are kept (band level, 'signal') and the rest dropped. Families without signal in any band are dropped. `rebound` = a hard band of its families: kept when it has signal or when a ramp family keeps its hard band."""
    sig = {g: has_signal(report_groups.get(g), min_mixed) for g in GROUPS}
    kept, dropped, ramp_fams = {}, {}, []
    for f in FAMILIES:
        cells = [f"{f}/{b}" for b in BANDS]
        if not any(sig[c] for c in cells):
            for c in cells: dropped[c] = "dropped: no signal in any band"
        elif sig[cells[0]]:
            ramp_fams.append(f)
            for c in cells: kept[c] = "signal" if sig[c] else "ramp-kept (easiest band has signal)"
        else:
            for c in cells:
                if sig[c]: kept[c] = "signal"
                else: dropped[c] = "dropped: no signal and no easier band with signal (no ramp)"
    if sig["rebound"]: kept["rebound"] = "signal"
    elif any(f in ramp_fams for f in REBOUND_FAMILIES): kept["rebound"] = "ramp-kept (hard band of a ramp family)"
    else: dropped["rebound"] = "dropped: no signal and no ramp family"
    return {"kept": kept, "dropped": dropped}


def row_kept(row, kept) -> bool:
    kept = set(kept)
    return ("rebound" in kept) if is_rebound(row) else (cell(row) in kept)


def filter_rows(rows, kept) -> list: return [r for r in rows if row_kept(r, kept)]


def shares(rows) -> dict:
    n = len(rows) or 1; c = Counter(r["family"] for r in rows)
    return {f: round(c[f] / n, 4) for f in FAMILIES}


def group_counts(rows) -> dict:
    c = Counter()
    for r in rows:
        c[cell(r)] += 1
        if is_rebound(r): c["rebound"] += 1
    return dict(c)


def reallocate(base: dict, kept) -> dict:
    """base {group: weight} -> weights of the kept groups proportional to their base weight (sum 1); deterministic."""
    k = {g: base[g] for g in base if g in set(kept)}; s = sum(k.values())
    return {g: round(v / s, 6) for g, v in sorted(k.items())} if s else {}


def load_kept(path) -> list:
    d = json.load(open(path))
    return sorted(d["kept"] if isinstance(d["kept"], list) else d["kept"].keys())


def assert_heldout_unchanged(heldout_before, heldout_after):
    assert [r["id"] for r in heldout_before] == [r["id"] for r in heldout_after], "the held-out set must never be filtered"


def main(argv=None):
    import argparse, sys
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("filter"); f.add_argument("--rows", required=True); f.add_argument("--kept", required=True); f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from crater_q.data import load_rows
    rows = load_rows(a.rows); kept = load_kept(a.kept); out = filter_rows(rows, kept)
    if not out: sys.exit("question_keep_bands keeps no question")
    with open(a.out, "w") as fh:
        for r in out: fh.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"kept {len(out)} of {len(rows)} rows; kept groups {kept}; family shares {shares(rows)} -> {shares(out)}")


if __name__ == "__main__": main()
