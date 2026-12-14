#!/usr/bin/env python3
"""Rubrics of the ALTERNATING-TURN dataset, and its comparison with the simultaneous dataset. CPU only, no model call. Thin: rubrics.py (add_round / metrics / combo_of) and tg_rubrics.py are reused;
first-action variety (entropy_bits, ACTIONS) is imported READ-ONLY from rubrics_extra.py (another agent is changing that file: if a name there moves, adapt HERE only; a local fallback exists).
Definitions (same code for both modes, so the numbers are comparable):
 - a PLAYER-TURN = one worm's move: one seat in one round of the simultaneous game, one turn of the alternating game. n = player-turns.
 - hit OWN-BLAST hit rate) = the enemy lost hp from the depth-0 blast(s) of the player's OWN shot in that player-turn (rubrics.own_blast; same code, same denominator in both modes; "hit_any" = the old
   'enemy lost hp from any source' number, legacy; in the simultaneous mode it also counted the enemy's own blast on itself). own_self_per_turn = hp the player lost from its own blast per player-turn (both modes);
   own_dealt_per_turn = enemy hp lost from the own blast per player-turn.
 - (old text) hit = the enemy lost hp in that turn/round; damage per turn = enemy hp lost; aim error = columns from the impact to the enemy's column (+.5) (60 = the shot left the map).
   Simultaneous: the enemy position AFTER its move of that round (rubrics.add_round, as in the review page). Alternating: the enemy's STANDING position when the shot is fired (it cannot move during
   my turn): for the SECOND mover that is where the enemy ended its own turn, for the FIRST mover where it stood after the second mover's last turn. First and second mover are reported separately.
 - first-action variety: share of walk / jump / shot as the first listed action, Shannon entropy in bits (max 1.585).
 - self-damage (alternating only): hp the mover lost in its own turn (own blast, falls, mines); both-hit and shot collisions are n/a in alternating mode.
 - first-mover win rate = decided games won by the first mover; draws = double kills + equal hp at the cap.
  python3 -m crater15.alt_rubrics [--alt DIR] [--sim DIR] [--out FILE.json]   -> prints the comparison and writes results/crater15_dataset_alt/compare.json"""
from __future__ import annotations
import argparse, contextlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import rubrics as R, tg_rubrics as TG, par_sim as P, dataset_maps as D, dataset_gen as G
from crater15 import alt_sim as AS, alt_dataset_gen as AG
from crater15.alt_config import CFG
try:
    from crater15.rubrics_extra import entropy_bits, ACTIONS, LOG2_3
except Exception:                                                                    # local fallback (READ-ONLY use of rubrics_extra; adapt here if it changes)
    import math
    ACTIONS = ("walk", "jump", "shot"); LOG2_3 = math.log2(3)
    def entropy_bits(counts):
        n = sum(counts.values()); return abs(-sum(c / n * math.log2(c / n) for c in counts.values() if c)) if n else None


@contextlib.contextmanager
def forced_maps():
    old = P.new_game; P.new_game = D.forced_new_game
    try: yield
    finally: P.new_game = old


def _acc_by(recs, run):
    """accepted parsed records of one run attempt: [(round, seat, action, ply)] in order."""
    return [r for r in recs if r["kind"] == "parsed" and r.get("run") == run and r.get("accepted")]


def new_group(self_damage=True):
    """self_damage=False (simultaneous mode): own damage cannot be separated from the enemy's in a round, reported n/a."""
    return {"T": R.new_tally(), "first": dict.fromkeys(ACTIONS, 0), "turns": 0, "selfdmg": 0 if self_damage else None, "selfhits": 0, "attempts": 0, "valid": 0, "tout": 0, "cut": 0, "dealt_turn": []}


def _add_log(gr, parsed):
    for r in parsed:
        gr["attempts"] += 1; gr["valid"] += 1 if r["valid"] else 0; gr["tout"] += r.get("tokens_out") or 0; gr["cut"] += 1 if r.get("finish") == "length" else 0


def _pseudo(rec):
    """alternating turn record -> a round-record shape for rubrics.add_round (seat t = the mover; the other seat has no shot)."""
    t = rec["team"]; e = 1 - t; sh = rec["shot"] or {"team": t, "fired": False}
    shots = [None, None]; shots[t] = sh; shots[e] = {"team": e, "fired": False}
    ex = sh.get("enemy_x", rec["end"]["x"][e]); a = rec["action"]
    return {"shots": shots, "damage": rec["damage"], "actions": [a, a], "after_jump": {"x": [ex, ex]}, "move_chain": [], "shot_chain": rec.get("chain", []), "drowned": rec["drowned"], "fell": rec.get("fell", []),
            "shoved": rec.get("shoved", []), "kills": rec["kills"], "steps": rec.get("steps")}


def alt_game(sm, d):
    """Replay a finished alternating game through the engine -> {"turns": [...], "game": AltGame, "ok": engine end == logged end}"""
    recs = [json.loads(l) for l in open(os.path.join(d, "calls.jsonl"))]
    done = next((r for r in recs if r["kind"] == "match_end" and r.get("status") == "completed"), None)
    if not done: return None
    run = done["run"]; acc = sorted(_acc_by(recs, run), key=lambda r: r["ply"]); g = AS.AltGame(sm["map_seed"], CFG.cap_rounds, first=sm["first_mover"])
    for r in acc:
        assert "AB"[g.mover()] == r["seat"], (sm["id"], r["ply"])
        g.step_turn({"action": r["action"], "invalid": None})
    return {"game": g, "recs": recs, "run": run, "ok": bool(g.end) and g.end["kind"] == done["end"]["kind"] and g.end["winner"] == done["end"]["winner"], "parsed": [r for r in recs if r["kind"] == "parsed" and r.get("run") == run]}


def sim_game(sm, d):
    recs = [json.loads(l) for l in open(os.path.join(d, "calls.jsonl"))]
    done = next((r for r in recs if r["kind"] == "match_end" and r.get("status") == "completed"), None)
    if not done: return None
    run = done["run"]; acc = {(r["round"], r["seat"]): r for r in _acc_by(recs, run)}
    with forced_maps():
        g = P.Game(sm["map_seed"], CFG.cap_rounds)
        for rd in range(1, CFG.cap_rounds + 1):
            if (rd, "A") not in acc or (rd, "B") not in acc: break
            g.step([{"action": acc[(rd, s)]["action"], "invalid": None} for s in "AB"])
            if g.end: break
    return {"game": g, "recs": recs, "run": run, "ok": bool(g.end) and g.end["kind"] == done["end"]["kind"] and g.end["winner"] == done["end"]["winner"], "parsed": [r for r in recs if r["kind"] == "parsed" and r.get("run") == run]}


def tally_alt(rep, groups, typegroups):
    g = rep["game"]; fm = g.first
    for t in g.turns:
        role = t["role"]; ps = _pseudo(t)
        for gr in (groups["all"], groups[role], typegroups["all"], typegroups[role]):
            R.add_round(gr["T"], ps, t["team"], None); gr["turns"] += 1; gr["selfdmg"] += t["damage"].get("AB"[t["team"]] + "1", 0); gr["selfhits"] += 1 if t["damage"].get("AB"[t["team"]] + "1", 0) > 0 else 0
            o = t["order"][0] if t["order"] else None
            if o: gr["first"][o] += 1
    for r in rep["parsed"]:
        role = "first" if r["seat"] == "AB"[fm] else "second"
        for gr in (groups["all"], groups[role], typegroups["all"], typegroups[role]): _add_log(gr, [r])


def tally_sim(rep, groups, typegroups):
    g = rep["game"]
    for rec in g.rounds:
        for t in (0, 1):
            for gr in (groups["all"], groups["A" if t == 0 else "B"], typegroups["all"]):
                R.add_round(gr["T"], rec, t, None); gr["turns"] += 1
                o = (rec.get("order") or [[], []])[t]
                if o: gr["first"][o[0]] += 1
    for r in rep["parsed"]:
        for gr in (groups["all"], groups[r["seat"]], typegroups["all"]): _add_log(gr, [r])


def finish(gr):
    """group -> JSON-friendly numbers (rubrics.metrics for the shared definitions + the extras)."""
    T = gr["T"]; T["calls"] = gr["attempts"]; T["valid"] = gr["valid"]; n = gr["turns"]; m = R.metrics([(T, None)])
    fe = entropy_bits(gr["first"]); fn = sum(gr["first"].values())
    return {"turns": n, "shots": T["shots"], "hit": m["hit"]["v"], "hit_any": m["hitany"]["v"], "own_self_per_turn": m["selfturn"]["v"], "own_dealt_per_turn": m["owndealt"]["v"], "aim": m["aim"]["v"], "aim_err": m["aim_raw"]["v"], "dmg_per_turn": T["dealt"] / n if n else None, "combo": T["combo"] / n if n else None,
            "wasted_grenade": T["wasted"] / n if n else None, "selfdmg_per_turn": gr["selfdmg"] / n if n and gr["selfdmg"] is not None else None, "valid": m["valid"]["v"], "retry_per_call": (gr["attempts"] - n) / n if n and gr["attempts"] else None,
            "tout_per_reply": gr["tout"] / gr["attempts"] if gr["attempts"] else None, "cut": gr["cut"] / gr["attempts"] if gr["attempts"] else None,
            "first_share": {k: (gr["first"][k] / fn if fn else None) for k in ACTIONS}, "first_entropy": fe, "first_n": fn}


def game_stats(sms):
    """sms = finished summaries (one mode) -> game-level numbers."""
    n = len(sms); done = [s for s in sms if s["status"] == "completed"]; kept = [s for s in sms if s["keep"]]
    draws = [s for s in done if s["end"] and s["end"].get("winner") is None]; dec = [s for s in done if s["end"] and s["end"].get("winner") is not None]
    out = {"games": n, "completed": len(done), "kept": len(kept), "kept_rate": len(kept) / n if n else None, "draws": len(draws), "draw_rate": len(draws) / len(done) if done else None,
           "double_kills": sum(1 for s in done if s["end"] and s["end"]["kind"] == "double_kill"), "cap_decided": sum(1 for s in dec if s["end"]["kind"] == "cap"), "kills": sum(1 for s in dec if s["end"]["kind"] == "kill"),
           "mean_rounds": sum(s["rounds_played"] or 0 for s in done) / len(done) if done else None, "restarts": sum(s["restarts"] for s in sms), "usd": sum(s["spent_usd"] for s in sms), "usd_per_game": sum(s["spent_usd"] for s in sms) / n if n else None,
           "kept_rows": sum(s["kept_rows"] for s in sms), "rows_per_kept_game": sum(s["kept_rows"] for s in kept) / len(kept) if kept else None, "a_wins": sum(1 for s in dec if s["end"]["winner"] == 0), "b_wins": sum(1 for s in dec if s["end"]["winner"] == 1)}
    if sms and sms[0].get("mode") == "alternating":
        out["first_wins"] = sum(1 for s in dec if s.get("winner_role") == "first"); out["second_wins"] = sum(1 for s in dec if s.get("winner_role") == "second")
        out["first_win_rate"] = out["first_wins"] / len(dec) if dec else None
        out["kept_rows_by_mover"] = {k: sum((s.get("kept_rows_by_mover") or {}).get(k, 0) for s in sms) for k in ("first", "second")}
    else: out["a_win_rate"] = out["a_wins"] / len(dec) if dec else None
    return out


def compute(alt_dir=None, sim_dir=None, manifest_alt=None, manifest_sim=None, progress=None):
    """-> {"sim": {...}, "alt": {...}, "by_type": {T: {"sim": game_stats, "alt": game_stats}}, "checks": {...}}"""
    alt_dir = alt_dir or CFG.run_dir; sim_dir = sim_dir or os.path.join(D.OUT_DIR, "run")
    ma = AG.load_manifest(manifest_alt); ms = json.load(open(manifest_sim or CFG.sim_manifest))
    out = {"sim": {"groups": {}}, "alt": {"groups": {}}, "by_type": {}, "checks": {"alt_replay_mismatch": [], "sim_replay_mismatch": []}, "alt_dir": alt_dir, "sim_dir": sim_dir}
    sgr = {k: new_group(False) for k in ("all", "A", "B")}; agr = {k: new_group() for k in ("all", "first", "second")}; sums = {"sim": [], "alt": []}
    sty = {}; aty = {t: {k: new_group() for k in ("all", "first", "second")} for t in D.KIND_IDS}; ssty = {t: {k: new_group(False) for k in ("all",)} for t in D.KIND_IDS}
    for g in ma["games"]:
        if g.get("status") != "active": continue
        sm, d = AG.find_summary(g, alt_dir)
        if sm:
            sums["alt"].append(sm)
            if sm["status"] == "completed":
                rep = alt_game(sm, d)
                if rep:
                    tally_alt(rep, agr, aty[g["kind_id"]])
                    if not rep["ok"]: out["checks"]["alt_replay_mismatch"].append(g["id"])
    for g in ms["games"]:
        if g.get("status") != "active": continue
        sm, d = G.find_summary(g, sim_dir, "games")
        if sm:
            sums["sim"].append(sm)
            if sm["status"] == "completed":
                rep = sim_game(sm, d)
                if rep:
                    tally_sim(rep, sgr, ssty[g["kind_id"]])
                    if not rep["ok"]: out["checks"]["sim_replay_mismatch"].append(g["id"])
        if progress: progress(g["id"])
    out["sim"] = {"games": game_stats(sums["sim"]), "groups": {k: finish(v) for k, v in sgr.items()}}
    out["alt"] = {"games": game_stats(sums["alt"]), "groups": {k: finish(v) for k, v in agr.items()}}
    for t in D.KIND_IDS:
        out["by_type"][t] = {"kind": D.KIND_IDS[t], "sim": game_stats([s for s in sums["sim"] if s["kind_id"] == t]), "alt": game_stats([s for s in sums["alt"] if s["kind_id"] == t]),
                             "alt_groups": {k: finish(v) for k, v in aty[t].items()}, "sim_all": finish(ssty[t]["all"])}
    p = [os.path.join(alt_dir, "games", g["id"], "calls.jsonl") for g in ma["games"] if os.path.exists(os.path.join(alt_dir, "games", g["id"], "calls.jsonl"))]
    out["alt"]["tg"] = None
    if p:                                                           # tg_rubrics.py is reused unchanged; it chokes on the per-game tg_summary records when several files are merged, so merge without them
        comb = os.path.join(alt_dir, "_tg_combined.jsonl"); n = 0
        with open(comb, "w") as f:
            for q in p:
                for line in open(q):
                    if '"tg_summary"' not in line and line.strip(): f.write(line if line.endswith("\n") else line + "\n"); n += 1
        try: out["alt"]["tg"] = TG.tg_rubrics(comb).get(AG.PROMPT)
        finally: os.remove(comb)
    return out


def table(c):
    pc = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"; f = lambda v, d=2: "n/a" if v is None else f"{v:.{d}f}"
    S, A = c["sim"]["groups"], c["alt"]["groups"]
    cols = [("simultaneous", S.get("all")), ("alternating", A.get("all")), ("alt FIRST mover", A.get("first")), ("alt SECOND mover", A.get("second"))]
    rows = [("player-turns", "turns", lambda v: str(v)), ("own-blast hit rate", "hit", pc), ("hit, any source (legacy)", "hit_any", pc), ("aim accuracy", "aim", pc), ("mean aim error (columns)", "aim_err", f), ("damage dealt per turn", "dmg_per_turn", f), ("own-blast self-damage per turn", "own_self_per_turn", f), ("self-damage per turn, any cause in own turn (alt only)", "selfdmg_per_turn", f),
            ("wasted grenades per turn", "wasted_grenade", f), ("valid answers (attempts)", "valid", pc), ("retries per accepted turn", "retry_per_call", f), ("first action entropy (bit, max 1.585)", "first_entropy", f)]
    L = [f"{'':40s}" + "".join(f"{n:>20s}" for n, _ in cols)]
    for lab, k, fm in rows: L.append(f"{lab:40s}" + "".join(f"{(fm(g[k]) if g else 'n/a'):>20s}" for _, g in cols))
    sg, ag = c["sim"]["games"], c["alt"]["games"]
    L.append(f"games {sg['games']} sim / {ag['games']} alt; kept {sg['kept']} / {ag['kept']}; draws {sg['draws']} / {ag['draws']}; mean rounds {f(sg['mean_rounds'], 1)} / {f(ag['mean_rounds'], 1)}; first-mover win rate {pc(ag.get('first_win_rate'))}")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--alt", default=CFG.run_dir); ap.add_argument("--sim", default=os.path.join(D.OUT_DIR, "run")); ap.add_argument("--out", default=os.path.join(CFG.out_dir, "compare.json")); a = ap.parse_args()
    c = compute(a.alt, a.sim); G.atomic_json(a.out, c); print(table(c)); print("replay mismatches:", c["checks"])
