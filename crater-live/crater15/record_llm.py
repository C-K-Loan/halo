#!/usr/bin/env python3
"""Re-play the accepted actions of a real LLM self-play run (calls.jsonl) through the same engine path (par_sim.Game.step) and write a replay-page match JSON
in the record.py format, plus per-round raw model replies. CPU only, no model call.  python3 -m crater15.record_llm"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, prompt as Pr

HERE = os.path.dirname(os.path.abspath(__file__))
KB = os.path.normpath(os.path.join(HERE, "..", "research", "kb", "crater15-data"))
CALLS = os.path.join(HERE, "runs2", "P1-tg", "calls.jsonl")
def seat_calls(recs, run, rd, seat):
    """every attempt of one seat in one round, with the full raw reply, parsed move, validity, tokens, cost (accepted one flagged)"""
    raw = {r["call"]: r for r in recs if r["kind"] == "raw" and r["run"] == run and "response" in r}
    out = []
    for r in recs:
        if r["kind"] == "parsed" and r["run"] == run and r["round"] == rd and r["seat"] == seat:
            rw = raw.get(r["call"]); txt = rw["response"]["choices"][0]["message"]["content"] if rw else ""
            out.append({"attempt": r["attempt"], "accepted": bool(r["accepted"]), "valid": bool(r["valid"]), "reason": r.get("invalid_reason"), "box": r.get("box"), "reply": txt, "prompt": "\n\n".join(m["content"] for m in (rw or {}).get("request", {}).get("messages", []) if isinstance(m.get("content"), str)) or None,
                        "tokens_in": r.get("tokens_in"), "tokens_out": r.get("tokens_out"), "cost_usd": r.get("cost_usd"), "seconds": r.get("seconds"), "finish": r.get("finish")})
    return sorted(out, key=lambda c: c["attempt"])


MID, LABEL = "c15-llm-P1-s3005", "Mistral Small 4 self-play, final P1, 5 rounds"


def main():
    recs = [json.loads(l) for l in open(CALLS)]
    start = next(r for r in recs if r["kind"] == "run_start"); seed, cap = start["seed"], P.CAP_ROUNDS
    acc = {(r["round"], r["seat"]): r for r in recs if r["kind"] == "parsed" and r["accepted"]}
    raw = {(r["round"], r["seat"], r["attempt"]): r for r in recs if r["kind"] == "raw"}
    real_hp = {r["round"]: r["hp"] for r in recs if r["kind"] == "round"}
    g = P.Game(seed, cap); s0 = g.s
    meta = {"id": MID, "seed": seed, "cap": cap, "policy": "llm", "order_mode": "llm", "noise_sd": 0.0, "collide_r": P.COLLIDE_R, "kind": s0.kind, "names": ["A1", "B1"],
            "heights0": s0.heights[:], "mines0": list(s0.mines), "crates0": list(s0.crates), "worms0": [[w.id, w.x, w.hp] for w in s0.worms],
            "note": "mistral-small-2603 vs itself (prompt P1, temperature 0.3); accepted actions re-played through the engine; log text is as team A (A1 = You) sees it"}
    diffs = []
    for rd in range(1, start["rounds"] + 1):
        parsed = [{"action": acc[(rd, s)]["action"], "invalid": None} for s in "AB"]
        rec = g.step(parsed)
        rec["text"] = Pr.describe_round(rec, 0, cap)
        rec["replies"] = [raw[(rd, s, acc[(rd, s)]["attempt"])]["response"]["choices"][0]["message"]["content"] for s in "AB"]
        rec["calls"] = [seat_calls(recs, start["run"], rd, s) for s in "AB"]
        rec["boxes"] = [acc[(rd, s)]["box"] for s in "AB"]
        hp = rec["end"]["hp"]; ok = hp == real_hp.get(rd); print("round", rd, "hp", hp, "logged", real_hp.get(rd), "OK" if ok else "DIFF")
        if not ok: diffs.append(rd)
        if g.end: break
    meta.update(rounds=g.rounds, end=g.end or {"kind": "5-round sample, nobody died (final hp %s)" % [w.hp for w in g.s.worms], "winner": None, "scores": [], "round": len(g.rounds)})
    for d in (os.path.join(HERE, "matches"), KB): json.dump(meta, open(os.path.join(d, MID + ".json"), "w"), separators=(",", ":"))
    ip = os.path.join(KB, "index.json"); idx = [e for e in json.load(open(ip)) if e["id"] != MID]
    idx.append({"id": MID, "policy": "llm", "order": "llm", "noise": 0.0, "seed": seed, "rounds": len(g.rounds), "end": "5 rounds, no end", "winner": None, "label": LABEL})
    json.dump(idx, open(ip, "w"), indent=1)
    print("final hp", [w.hp for w in g.s.worms], "diffs", diffs)


if __name__ == "__main__": main()
