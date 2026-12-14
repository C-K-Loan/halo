"""Rubric scoring. Every mechanical item is computed from the simulator alone,
so it is exact and free. Items marked LLM need a judge model and are specified
in RUBRIC.md; they are not computed here.

Turn items (one row per move a player makes):
  valid          the answer parsed and was legal
  hit            the move did net damage to the enemy (value > 0)
  value / best   move value and the oracle's best value in the same position
  aim_error      columns between the impact and the nearest enemy (ballistic shots)
  self_damage    HP the player's own team lost on this move
  weapon_match   same weapon as the oracle chose
  wasted_ammo    a limited weapon was spent for no gain
  plan_target_ok the plan names an enemy and the shot went in that enemy's direction
  combo          style points for chains and knock-on effects (see oracle.combo_points).
                 Optional: shown beside the score, never part of it.
"""
from __future__ import annotations

import re

from .oracle import combo_points

from .sim import BALLISTIC, W, WEAPONS

WEIGHTS = {"skill": 35, "accuracy": 20, "validity": 15, "safety": 15, "outcome": 15}
AIM_CAP = 60.0


def score_turn(before, action: dict, ev: dict, after, value: float, best_value: float, best_action: dict) -> dict:
    team = before.team
    me = before.active()
    weapon = ev.get("weapon", "skip")
    enemies = before.alive(1 - team)
    own_before = {w.id: w.hp for w in before.worms if w.team == team}
    self_damage = sum(own_before[w.id] - w.hp for w in after.worms if w.team == team)
    row = {"turn": ev["turn"], "worm": ev["worm"], "valid": not ev.get("invalid"), "hit": value > 0,
           "value": round(value, 1), "best": round(best_value, 1), "self_damage": self_damage,
           "weapon": weapon, "oracle_weapon": best_action.get("weapon"),
           "weapon_match": weapon == best_action.get("weapon"),
           "wasted_ammo": WEAPONS.get(weapon, {}).get("ammo") is not None and value <= 0 and weapon != "teleport",
           "aim_error": None, "plan_target_ok": None, "combo": combo_points(ev, team),
           "chain": len([c for c in ev.get("chain", []) if c[3] > 0]),
           # movement (added later; older stored rows lack these keys, use move_match() which tolerates that)
           "moved": bool(action.get("move") or action.get("jump")),
           "walked": bool(action.get("move")), "jumped": bool(action.get("jump")),
           "oracle_moved": bool(best_action.get("move") or best_action.get("jump")),
           "oracle_walked": bool(best_action.get("move")), "oracle_jumped": bool(best_action.get("jump"))}
    if weapon in BALLISTIC and ev.get("impacts") and enemies:
        x, _, outcome = ev["impacts"][0]
        row["aim_error"] = AIM_CAP if outcome in ("out", "timeout") else round(
            min(AIM_CAP, min(abs(x - (e.x + 0.5)) for e in enemies)), 1)
    plan = action.get("plan")
    if plan and me is not None and weapon in BALLISTIC:
        named = [e for e in enemies if re.search(rf"\b{e.id}\b", plan)]
        if named:
            want_right = named[0].x > ev.get("moved_to", me.x)
            row["plan_target_ok"] = (action["angle"] < 90) == want_right or action["angle"] == 90
    return row


def move_match(rows: list) -> dict:
    """Move-match rate: of the positions where the oracle walked and/or jumped, how often the player did too.
    Reported beside weapon_match_rate. None where the oracle never moved in the rows."""
    def rate(oracle_key, own_key):
        sel = [r for r in rows if r.get(oracle_key)]
        return (round(sum(bool(r.get(own_key)) for r in sel) / len(sel), 3) if sel else None), len(sel)
    mm, n = rate("oracle_moved", "moved")
    wm, nw = rate("oracle_walked", "walked")
    jm, nj = rate("oracle_jumped", "jumped")
    return {"move_match_rate": mm, "oracle_move_n": n, "walk_match_rate": wm, "oracle_walk_n": nw,
            "jump_match_rate": jm, "oracle_jump_n": nj}


def score_match(rows: list, result: str) -> dict:
    """Aggregate one player's turn rows into the rubric card for a match."""
    n = len(rows)
    if not n:
        return {"turns": 0, "score": 0.0}
    best = sum(r["best"] for r in rows)
    aims = [r["aim_error"] for r in rows if r["aim_error"] is not None]
    plans = [r["plan_target_ok"] for r in rows if r["plan_target_ok"] is not None]
    self_dmg = sum(r["self_damage"] for r in rows)
    half = len(aims) // 2
    card = {
        "turns": n,
        "result": result,
        "valid_rate": round(sum(r["valid"] for r in rows) / n, 3),
        "hit_rate": round(sum(r["hit"] for r in rows) / n, 3),
        "oracle_share": round(sum(max(0.0, r["value"]) for r in rows) / best, 3) if best > 0 else None,
        "aim_error_mean": round(sum(aims) / len(aims), 1) if aims else None,
        "aim_error_first_half": round(sum(aims[:half]) / half, 1) if half else None,
        "aim_error_second_half": round(sum(aims[half:]) / (len(aims) - half), 1) if half else None,
        "self_damage": self_dmg,
        "self_hit_turns": sum(1 for r in rows if r["self_damage"] > 0),
        "weapon_match_rate": round(sum(r["weapon_match"] for r in rows) / n, 3),
        "wasted_ammo": sum(r["wasted_ammo"] for r in rows),
        "plan_target_rate": round(sum(plans) / len(plans), 3) if plans else None,
        "combo_total": sum(r.get("combo", 0) for r in rows),
        "combo_best": max(r.get("combo", 0) for r in rows),
        "combo_turns": sum(1 for r in rows if r.get("combo", 0) > 0),
        "chain_best": max(r.get("chain", 0) for r in rows),
    }
    parts = {
        "skill": min(1.0, card["oracle_share"] or 0.0),
        "accuracy": card["hit_rate"],
        "validity": card["valid_rate"],
        "safety": 1.0 - min(1.0, self_dmg / 100.0),
        "outcome": {"win": 1.0, "draw": 0.5, "loss": 0.0}[result],
    }
    card["parts"] = {k: round(v, 3) for k, v in parts.items()}
    card["score"] = round(sum(WEIGHTS[k] * parts[k] for k in WEIGHTS), 1)
    return card


def fit_elo(games: list, anchor: str, anchor_elo: float = 1000.0, iters: int = 400) -> dict:
    """Bradley-Terry strengths as Elo. `games` is a list of (a, b, wins_a, wins_b, draws).
    One virtual drawn game against the anchor keeps a perfect record finite."""
    players = sorted({p for g in games for p in g[:2]})
    wins = {p: 0.0 for p in players}
    pair = {}
    for a, b, wa, wb, d in games:
        wins[a] += wa + d / 2
        wins[b] += wb + d / 2
        pair[(a, b)] = pair.get((a, b), 0) + wa + wb + d
    for p in players:
        if p != anchor:
            wins[p] += 0.5
            wins[anchor] += 0.5
            pair[(p, anchor)] = pair.get((p, anchor), 0) + 1
    s = {p: 1.0 for p in players}
    for _ in range(iters):
        new = {}
        for p in players:
            den = 0.0
            for (a, b), n in pair.items():
                if p in (a, b):
                    o = b if p == a else a
                    den += n / (s[p] + s[o])
            new[p] = wins[p] / den if den else s[p]
        s = new
    import math
    base = math.log10(s[anchor])
    played = {p: 0 for p in players}
    record = {p: [0, 0, 0] for p in players}
    for a, b, wa, wb, d in games:
        played[a] += wa + wb + d
        played[b] += wa + wb + d
        record[a][0] += wa; record[a][1] += wb; record[a][2] += d
        record[b][0] += wb; record[b][1] += wa; record[b][2] += d
    return {p: {"elo": round(anchor_elo + 400 * (math.log10(s[p]) - base)), "games": played[p],
                "wins": record[p][0], "losses": record[p][1], "draws": record[p][2]} for p in players}


__all__ = ["score_turn", "move_match", "score_match", "fit_elo", "WEIGHTS", "W"]
