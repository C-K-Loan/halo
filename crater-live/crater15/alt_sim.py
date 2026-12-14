"""Crater 1.5 ALTERNATING-TURN engine (opt-in second mode; par_sim.py and the simultaneous mode are NOT edited, only imported).
Same rules as Crater 1.5 (maps, one worm per team, bazooka + grenade, walk <= 12, one jump of 8, mines, water, crates, grenade limit, ORDER rule: up to 3 actions in a chosen order,
exactly one shot, never a shared column). ONLY the timing differs: the players alternate. A ROUND = the first mover's whole turn, then the second mover's whole turn (who sees the result).
A turn = the mover's up to 3 ordered actions run ONE AFTER THE OTHER on the live state (a walk/jump through par_sim.walk_b/jump_b with the other worm's column blocked, mines tripped right
after the move, a shot flown from where the worm now stands and its blast landing completely before the next action). No steps, no simultaneous blast set, no shot collision.
Defaults (alt_config.CFG, each a one-line change): first mover fixed within a game; cap 25 rounds (= 50 turns, the cap is checked after the second mover's turn of round 25); wind rolled once per
round (master state turn = 2 x round during both turns, par_sim.rules patches sim.wind_for to turn // 2); crates drop after rounds 8/16/24 (sim._end_of_turn at the end of the round);
a worm that dies ends the match AT ONCE (the rest of that turn is not played, a killed worm gets no last turn); draws: one blast kills both (double_kill) or equal hp at the cap; no hp/ammo
compensation; an invalid answer ends the match at once with the SPIRAL rewards of par_sim.REWARD_SCALES.
Record schema: AltGame.turns = one TURN record per ply (steps in the par_sim step schema with kinds = [kind, None] or [None, kind]); AltGame.round_records() joins the two turns of a round
into the par_sim ROUND record shape (up to 6 steps, one idle player per step) for the replay page and the stored match JSONs."""
from __future__ import annotations
import os, sys

C = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if C not in sys.path: sys.path.insert(0, C)
from crater15 import par_sim as P, dataset_maps as D
from crater15.alt_config import CFG
from crater import sim
from crater.sim import fly, _end_of_turn


def new_state(seed, cap=CFG.cap_rounds, hp=P.HP):
    """Fresh 1v1 state: dataset seeds get their map kind from the seed (same maps and start positions as the simultaneous dataset), any other seed the default generator. No global patching."""
    ks = D.kind_of_seed(seed)
    return D.make_state(seed, ks[1], cap, hp) if ks else D._orig_new_game(seed, cap, hp)


def _pos(s): return {"x": [w.x for w in s.worms], "hp": [w.hp for w in s.worms]}


def resolve_turn(s, team, act, rnd):
    """Play the VALID action `act` (with an "order" list, or the legacy fixed slots) of worm `team` on state s: its up to 3 actions one after another. Mutates s; returns the turn record.
    Stops at once when a worm dies (the match is decided)."""
    with P.rules():
        me, en = s.worms[team], s.worms[1 - team]
        ev = P._ev(); plan = [k for k in P.plan_of(act) if k]
        rec = {"round": rnd, "team": team, "wind": P.wind_of(s.seed, rnd), "action": dict(act), "order": list(plan), "start": _pos(s), "mines_before": list(s.mines), "crates_before": list(s.crates),
               "heights_before": s.heights[:], "ammo_before": dict(s.ammo[team]), "steps": [], "moves": {}, "shot": None, "played": []}
        for kind in plan:
            if not me.alive or not en.alive: break
            n = len(rec["steps"]) + 1; chain0 = len(ev.get("chain", [])); d0 = dict(ev["damage"]); k0 = list(ev["kills"]); sh0 = len(ev.get("shoved", []))
            kinds = [None, None]; kinds[team] = kind
            st = {"step": n, "kinds": kinds, "start": _pos(s), "moves": [None, None], "shots": [None, None]}
            if kind in ("walk", "jump"):
                x0, ox = me.x, en.x; blocked = {ox}
                if kind == "walk":
                    dx = act.get("move", 0); lim = abs(dx); d = 1 if dx > 0 else -1
                    if dx: P.walk_b(s, me, dx, ev, blocked)
                else:
                    d = 1 if act["jump"].endswith("right") else -1; lim = P.JUMP_D
                    P.jump_b(s, me, "jump", d, ev, blocked)
                P.trip_mines(s, ev)
                blk = bool(lim and (ox - x0) * d > 0 and abs(ox - x0) <= lim and me.x == ox - d)
                st["moves"][team] = {"type": kind, "to": me.x, "blocked": blk}
                key = "move" if kind == "walk" else "jump"; rec["moves"][key + "_to"] = me.x
                if blk: rec["moves"][key + "_blocked"] = True
            st["after_move"] = _pos(s); st["move_chain"] = list(ev.get("chain", []))[chain0:]
            st["heights_mid"] = s.heights[:]; st["mines_mid"] = list(s.mines); st["crates_mid"] = list(s.crates)
            if kind == "shot" and me.alive:
                sh = {"team": team, "step": n, "weapon": act["weapon"], "angle": act["angle"], "power": act["power"], "fired": False}
                if "fuse" in act: sh["fuse"] = act["fuse"]
                if act["weapon"] in s.ammo[team]: s.ammo[team][act["weapon"]] -= 1
                path = []; x, y, out = fly(s, me, act["angle"], act["power"], act["weapon"], act.get("fuse", 3), path)
                sh.update(fired=True, from_=[me.x, s.heights[me.x]], impact=[round(x, 2), round(y, 2), out], path=P._thin(path), enemy_x=en.x, enemy_ground=s.heights[en.x])
                st["shots"][team] = sh; rec["shot"] = sh
                c1 = len(ev.get("chain", []))
                if out in ("ground", "worm", "fuse"): P.blast_waves(s, [(x, y, act["weapon"], 0)], ev)
                st["shot_chain"] = ev.get("chain", [])[c1:]
            else: st["shot_chain"] = []
            st["damage"] = {i: v - d0.get(i, 0) for i, v in ev["damage"].items() if v - d0.get(i, 0)}
            st["kills"] = [x for x in ev["kills"] if x not in k0]
            if len(ev.get("shoved", [])) > sh0: st["shoved"] = ev["shoved"][sh0:]
            st["end"] = _pos(s); st["heights_end"] = s.heights[:]; st["mines_end"] = list(s.mines); st["crates_end"] = list(s.crates)
            rec["steps"].append(st); rec["played"].append(kind)
        rec["chain"] = list(ev.get("chain", []))
        rec["damage"] = dict(ev["damage"]); rec["kills"] = list(ev["kills"]); rec["drowned"] = list(ev["drowned"])
        for k in ("shoved", "fell", "crates"):
            if k in ev: rec[k] = ev[k]
        rec["end"] = _pos(s); rec["mines_after"] = list(s.mines); rec["crates_after"] = list(s.crates); rec["heights_after"] = s.heights[:]
        return rec


class AltGame:
    """One alternating-turn match. step_turn(parsed) plays the turn of mover() with p = {"action": validated dict or None, "invalid": reason or None}. self.end is set when the match is over."""
    def __init__(self, seed, cap=CFG.cap_rounds, hp=P.HP, first=0):
        assert first in (0, 1)
        self.s = new_state(seed, cap, hp); self.seed, self.cap, self.first, self.end = seed, cap, first, None
        self.turns = []; self.ply = 0; self.s.turn = 0; self.s.max_turns = 2 * cap

    # ---- who is to move ----
    @property
    def round(self): return self.ply // 2                          # 0-based round of the turn about to be played
    def mover(self): return self.first if self.ply % 2 == 0 else 1 - self.first
    def seat_role(self, seat): return "first" if seat == self.first else "second"
    def view(self, seat): return P.view(self.s, seat)              # parse.parse_reply(game.view(seat), ...): wind of this round, team to move = seat

    # ---- ends ----
    def _finish(self, kind, winner, rnd, **extra):
        sc = [0.5, 0.5] if winner is None else ([1, 0] if winner == 0 else [0, 1])
        self.end = {"kind": kind, "winner": winner, "round": rnd, "turns": len(self.turns), "scores": sc, "first": self.first, **extra}
        if kind != "invalid":
            self.end["rewards"] = {k: ([v["draw"]] * 2 if winner is None else [v["win"], v["loss"]] if winner == 0 else [v["loss"], v["win"]]) for k, v in P.REWARD_SCALES.items()}

    def step_turn(self, parsed):
        assert not self.end, "match is over"
        seat = self.mover(); r = self.round; why = parsed.get("invalid") or (None if parsed.get("action") else "no action")
        if why:
            bad = [None, None]; bad[seat] = why
            self._finish("invalid", 1 - seat, r + 1, invalid=bad, invalid_seat=seat)
            self.end["rewards"] = {k: [v["invalid"] if b else v["opp_of_invalid"] for b in bad] for k, v in P.REWARD_SCALES.items()}
            return None
        rec = resolve_turn(self.s, seat, parsed["action"], r); rec["ply"] = self.ply; rec["role"] = self.seat_role(seat); self.turns.append(rec); self.ply += 1
        a, b = self.s.worms
        if not a.alive or not b.alive:
            if not a.alive and not b.alive: self._finish("double_kill", None, r + 1)
            else: self._finish("kill", 1 if not a.alive else 0, r + 1)
            return rec
        if self.ply % 2 == 0:                                      # the round is complete: crate drop (rounds 8/16/24) as the simultaneous mode, then the next round's wind
            ev = P._ev(); self.s.turn = r; _end_of_turn(self.s, ev); self.s.turn = 2 * (r + 1)
            if "crate_drop" in ev: rec["crate_drop"] = ev["crate_drop"]
            rec["mines_after"], rec["crates_after"] = list(self.s.mines), list(self.s.crates)
            if self.ply >= 2 * self.cap:
                win = 0 if a.hp > b.hp else 1 if b.hp > a.hp else None
                self._finish("cap" if win is not None else "cap_draw", win, r + 1)
        return rec

    def over(self): return self.end is not None

    # ---- joined round records (replay page, stored matches) ----
    def round_records(self):
        out = []
        for r in range(0, (len(self.turns) + 1) // 2):
            ts = self.turns[2 * r:2 * r + 2]; t0 = ts[0]
            rec = {"round": r, "wind": t0["wind"], "start": t0["start"], "mines_before": t0["mines_before"], "crates_before": t0["crates_before"], "heights_before": t0["heights_before"],
                   "actions": [None, None], "order": [[], []], "moves": [{}, {}], "shots": [None, None], "steps": [], "damage": {}, "kills": [], "drowned": [], "turn_roles": []}
            for t in ts:
                seat = t["team"]; rec["actions"][seat] = dict(t["action"]); rec["order"][seat] = list(t["played"]); rec["moves"][seat] = dict(t["moves"]); rec["shots"][seat] = t["shot"]
                rec["turn_roles"].append({"seat": seat, "role": t["role"]})
                for st in t["steps"]:
                    st2 = dict(st); st2["step"] = len(rec["steps"]) + 1
                    if st2["shots"][seat]: st2["shots"] = [dict(x, step=st2["step"]) if x else None for x in st2["shots"]]
                    rec["steps"].append(st2)
                for k, v in t["damage"].items(): rec["damage"][k] = rec["damage"].get(k, 0) + v
                rec["kills"] += [k for k in t["kills"] if k not in rec["kills"]]; rec["drowned"] += t["drowned"]
                for k in ("shoved", "fell", "crates"):
                    if k in t: rec.setdefault(k, []).extend(t[k])
                if "crate_drop" in t: rec["crate_drop"] = t["crate_drop"]
            last = ts[-1]
            for t in (0, 1):
                if rec["actions"][t] is None: rec["actions"][t] = {"weapon": "bazooka", "angle": 90, "power": 1, "no_turn": True}
                if rec["shots"][t] is None: rec["shots"][t] = {"team": t, "fired": False, "why": "no shot" if any(x["seat"] == t for x in rec["turn_roles"]) else "no turn this round"}
            rec["end"] = last["end"]; rec["mines_after"] = last["mines_after"]; rec["crates_after"] = last["crates_after"]; rec["heights_after"] = last["heights_after"]
            first_shot = next((st for st in rec["steps"] if any(st["shots"])), rec["steps"][-1] if rec["steps"] else None)
            rec["after_move"] = dict(first_shot["after_move"]) if first_shot else dict(rec["start"]); rec["after_jump"] = dict(rec["after_move"])
            rec["heights_mid"] = first_shot["heights_mid"] if first_shot else rec["heights_before"]; rec["mines_mid"] = first_shot["mines_mid"] if first_shot else rec["mines_before"]
            rec["move_chain"] = [c for st in rec["steps"] for c in st["move_chain"]]; rec["shot_chain"] = [c for st in rec["steps"] for c in st["shot_chain"]]
            out.append(rec)
        return out
