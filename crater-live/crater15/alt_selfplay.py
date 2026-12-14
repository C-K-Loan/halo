"""Crater 1.5 ALTERNATING-TURN self-play loop (teacher-generation semantics identical to selfplay.run_tg): the FIRST mover acts and its turn is resolved, then the SECOND mover gets a fresh prompt
that already shows the result. An invalid turn is replayed (same prompt, fresh sample) up to 2 times; a seat that fails 3 times aborts the match, which restarts (same seed = same map, same
first mover), at most 2 restarts. selfplay.py is only imported (Caller, HardCap, constants). NO model call happens here unless the caller hands in a real selfplay.Caller; tests hand in a fake.
  run_turns(a, cl, tp, grammar, d, first, game_factory=None) -> summary dict {status completed|gave_up|hard_cap, run_attempts, restarts, spent_usd}"""
from __future__ import annotations
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, parse, selfplay as S
from crater15 import alt_prompt as AP, alt_sim as AS
from crater15.alt_config import CFG


def _turn_text(g, rec, seat): return AP.describe_turn(rec, seat, g.cap)


def run_turns(a, cl, tp, grammar, d, first, game_factory=None):
    """`a` = namespace with prompt, seed, rounds (cap), max_restarts. `cl` = a selfplay.Caller(tg=True) or a fake. `game_factory(seed, cap, first)` lets tests keep a handle on the game."""
    base = cl.run_id; summary = {"status": "gave_up", "run_attempts": 0, "restarts": 0}; factory = game_factory or (lambda seed, cap, first: AS.AltGame(seed, cap, first=first))
    for k in range(1, 2 + a.max_restarts):
        cl.run_id = f"{base}-{k}"; summary["run_attempts"] = k; summary["restarts"] = k - 1; spent0 = cl.spent
        g = factory(a.seed, a.rounds, first); cl.current_game = g; common = {"run": cl.run_id, "match": base, "run_attempt": k, "prompt": a.prompt}
        cl.log({"kind": "run_start", **common, "mode": "alternating", "first_mover": first, "restart_of": None if k == 1 else f"{base}-{k - 1}", "template": tp, "grammar": grammar, "seed": a.seed, "rounds": a.rounds,
                "model": S.MODEL, "teacher_gen": True, "max_tokens": cl.max_tokens, "temperature": getattr(cl, "temperature", S.TEMP), "top_p": None, "top_p_note": "not sent (API default)",
                "attempts_per_turn": CFG.attempts_per_turn, "max_restarts": a.max_restarts, "hard_usd": cl.hard, "run_set": getattr(a, "run_set", None),
                "note": "alternating turns; retries are fresh samples at the same temperature, same prompt, same pre-turn state"})
        abort = None
        try:
            while not g.end:
                seat = g.mover(); r = g.round; role = g.seat_role(seat); ply = g.ply
                text = AP.build_prompt(g, seat, tp)[0]                   # built ONCE from the pre-turn state: every attempt re-sends exactly this text
                acc = None; first_call = None
                for att in range(1, CFG.attempts_per_turn + 1):
                    meta = {"round": r + 1, "seat": "AB"[seat], "role": role, "ply": ply, "run_attempt": k, "match": base, "attempt": att, "retry_of": first_call, "attempt_kind": "first" if att == 1 else "retry"}
                    n0 = cl.n + 1; rec = cl.call(text, meta)
                    if att == 1: first_call = n0
                    if rec.get("failed"): p = {"action": None, "invalid": "call failed: " + json.dumps(rec["error"])[:200], "note": "", "box": None}
                    else: p = parse.parse_reply(g.view(seat), rec["reply"], rec["finish"], grammar)
                    ok = p["invalid"] is None
                    cl.log({"kind": "parsed", **common, "round": r + 1, "seat": "AB"[seat], "role": role, "ply": ply, "attempt": att, "retry_of": first_call if att > 1 else None, "call": n0, "attempt_kind": meta["attempt_kind"],
                            "valid": ok, "accepted": ok, "invalid_reason": p["invalid"], "action": p["action"], "note": p["note"], "box": p["box"],
                            **{kk: rec.get(kk) for kk in ("tokens_in", "tokens_out", "seconds", "cost_usd", "finish")}})
                    if ok: acc = p; break
                if acc is None: abort = f"round {r + 1} seat {'AB'[seat]} ({role}): {CFG.attempts_per_turn} attempts all invalid"; break
                trec = g.step_turn(acc)
                cl.log({"kind": "turn", **common, "round": r + 1, "seat": "AB"[seat], "role": role, "ply": ply, "damage": trec["damage"], "hp": trec["end"]["hp"], "x": trec["end"]["x"], "text": _turn_text(g, trec, seat)})
        except S.HardCap as e:
            cl.log({"kind": "match_end", **common, "status": "hard_cap", "reason": str(e), "rounds_played": g.round + (1 if g.ply % 2 else 0), "turns_played": len(g.turns), "spent_usd": round(cl.spent - spent0, 6), "total_spent_usd": round(cl.spent, 6)})
            summary["status"] = "hard_cap"; break
        if abort:
            cl.log({"kind": "match_end", **common, "status": "aborted", "reason": abort, "rounds_played": (g.ply + 1) // 2, "turns_played": len(g.turns), "spent_usd": round(cl.spent - spent0, 6), "total_spent_usd": round(cl.spent, 6)})
            continue
        cl.log({"kind": "match_end", **common, "status": "completed", "end": g.end, "rounds_played": g.end["round"], "turns_played": len(g.turns), "first_mover": first, "hp": [w.hp for w in g.s.worms],
                "spent_usd": round(cl.spent - spent0, 6), "total_spent_usd": round(cl.spent, 6)})
        summary["status"] = "completed"; break
    summary["spent_usd"] = round(cl.spent, 6); cl.log({"kind": "tg_summary", "match": base, "prompt": a.prompt, **summary}); return summary
