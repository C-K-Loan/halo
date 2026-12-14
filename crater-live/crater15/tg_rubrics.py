"""Teacher-gen rubrics from runs/<P>-tg/calls.jsonl (see TEACHER_GEN_NOTES.md for the definitions). No model, no engine.
  from crater15.tg_rubrics import tg_rubrics;  tg_rubrics("runs/P1-tg/calls.jsonl")  (or a list of files)
  -> {prompt: {"all": M, "A": M, "B": M}} with M =
     turns, turns_with_retry, retry_rate, mean_attempts, turns_aborted (3 failures), abort_rate,
     cost_accepted_usd, cost_retry_usd, cost_restart_usd, cost_total_usd, waste_share   (per seat; cost_restart_usd = every attempt inside an aborted/hard-capped run attempt)
     and, only in "all": matches, matches_completed, matches_gave_up, run_attempts, restarts, restarts_per_completed_match, share_matches_needing_restart."""
import json, sys


def _read(paths):
    for p in ([paths] if isinstance(paths, str) else paths):
        for line in open(p):
            line = line.strip()
            if line: yield json.loads(line)


def _metrics(turns, costs):
    n = len(turns); wr = sum(1 for t in turns.values() if t["n"] >= 2); ab = sum(1 for t in turns.values() if not t["accepted"])
    tot = costs["acc"] + costs["retry"] + costs["restart"]
    return {"turns": n, "turns_with_retry": wr, "retry_rate": wr / n if n else None, "mean_attempts": sum(t["n"] for t in turns.values()) / n if n else None,
            "turns_aborted": ab, "abort_rate": ab / n if n else None, "cost_accepted_usd": round(costs["acc"], 6), "cost_retry_usd": round(costs["retry"], 6),
            "cost_restart_usd": round(costs["restart"], 6), "cost_total_usd": round(tot, 6), "waste_share": (costs["retry"] + costs["restart"]) / tot if tot else None}


def tg_rubrics(paths):
    recs = [r for r in _read(paths) if r.get("prompt")]
    status = {}                                                    # (prompt, run) -> completed / aborted / hard_cap
    for r in recs:
        if r["kind"] == "match_end": status[(r["prompt"], r["run"])] = r.get("status")
    out = {}
    for pr in sorted({r["prompt"] for r in recs}):
        rs = [r for r in recs if r["prompt"] == pr]
        per = {k: ({}, {"acc": 0.0, "retry": 0.0, "restart": 0.0}) for k in ("all", "A", "B")}
        for r in (x for x in rs if x["kind"] == "parsed"):
            c = r.get("cost_usd") or 0.0; st = status.get((pr, r["run"]))
            bucket = "restart" if st != "completed" else ("acc" if r["accepted"] else "retry")
            key = (r["run"], r["round"], r["seat"])
            for k in ("all", r["seat"]):
                turns, costs = per[k]; t = turns.setdefault(key, {"n": 0, "accepted": False}); t["n"] += 1; t["accepted"] |= bool(r["accepted"]); costs[bucket] += c
        res = {k: _metrics(*per[k]) for k in per}
        matches = {}
        for (p2, run), st in status.items():
            if p2 != pr: continue
            m = next((x.get("match", x["run"]) for x in rs if x["run"] == run), run); matches.setdefault(m, []).append(st)
        for x in rs:                                               # a run attempt with no match_end (process killed) counts as an unfinished attempt
            if x["kind"] == "run_start" and (pr, x["run"]) not in status: matches.setdefault(x.get("match", x["run"]), []).append("unfinished")
        done = [m for m, s in matches.items() if "completed" in s]; attempts = sum(len(s) for s in matches.values())
        restarts = sum(len(s) - 1 for s in matches.values()); need = sum(1 for s in matches.values() if len(s) > 1)
        res["all"].update({"matches": len(matches), "matches_completed": len(done), "matches_gave_up": len(matches) - len(done), "run_attempts": attempts, "restarts": restarts,
                           "restarts_per_completed_match": restarts / len(done) if done else None, "share_matches_needing_restart": need / len(matches) if matches else None})
        out[pr] = res
    return out


if __name__ == "__main__": print(json.dumps(tg_rubrics(sys.argv[1:]), indent=1))


def page_blocks(paths=None):
    """Hook for review_build.extra_blocks(): HTML block(s) with the retry/restart rubrics of the teacher-gen files (default: runs2/*-tg/calls.jsonl). [] when there are none."""
    import glob, html, os
    here = os.path.dirname(os.path.abspath(__file__))
    paths = [p for p in (paths if paths is not None else sorted(glob.glob(os.path.join(here, "runs2", "*-tg", "calls.jsonl")))) if os.path.exists(p) and os.path.getsize(p)]
    if not paths: return []
    res = tg_rubrics(paths); E = html.escape
    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"; usd = lambda v: f"${v:.4f}"
    cols = [("matches_completed", "completed", lambda v: str(v)), ("restarts", "restarts", str), ("run_attempts", "run attempts", str), ("turns", "turns", str), ("turns_with_retry", "turns with a retry", str),
            ("retry_rate", "retry rate", pct), ("mean_attempts", "mean attempts / turn", lambda v: "n/a" if v is None else f"{v:.2f}"), ("turns_aborted", "turns aborted (3 failures)", str), ("abort_rate", "abort rate", pct),
            ("cost_accepted_usd", "cost accepted", usd), ("cost_retry_usd", "cost of retries", usd), ("cost_restart_usd", "cost of restarts", usd), ("cost_total_usd", "cost total", usd), ("waste_share", "waste share", pct)]
    rows = []
    for pr, r in res.items():
        for seat in ("all", "A", "B"):
            m = r[seat]; whole = seat == "all"
            rows.append("<tr><th>" + E(pr) + ("" if seat == "all" else f" seat {seat}") + "</th>" + "".join(f"<td class=v>{E(f(m[k]) if (whole or k in m) else '')}</td>" for k, _, f in cols) + "</tr>")
    head = "<tr><th>prompt</th>" + "".join(f"<th>{E(h)}</th>" for _, h, _ in cols) + "</tr>"
    return ["<h2>Teacher-gen retries and restarts (run 2)</h2><p class=note>From runs2/&lt;P&gt;-tg/calls.jsonl, definitions in TEACHER_GEN_NOTES.md. A turn is (run attempt, round, seat); an invalid answer is replayed up to 2 times, a seat failing 3 times restarts the match. "
            "The chart above shows only the accepted trace of the completed run attempt; retried and restarted attempts appear only here (costs included).</p><div class=scroll><table class=tbl>" + head + "".join(rows) + "</table></div>"]
