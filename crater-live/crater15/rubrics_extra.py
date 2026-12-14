#!/usr/bin/env python3
"""Three cheap rubrics computed from STORED round logs only (no model call, no engine replay, no oracle). Pure functions over a match record
(dict with "rounds", optionally "kind"; as written by record.py / record_llm_kind.py / par_sim.Game.rounds) or a list of round records.

(a) AIM, OLD vs NEW POSITION. Both worms move in the same round, so a shooter that aims at where the enemy stood when the round began ("old") misses a worm that walked away;
    a shooter that leads its target aims where the enemy will be ("new"). For every fired shot with a landing point (impact x):
      d_old = |impact x - (enemy x at the START of the round + .5)|            round["start"]["x"][enemy]
      d_new = |impact x - (enemy x AFTER ITS walk/jump actions + .5)|          round["after_jump"]["x"][enemy]  (positions after the enemy's moves, before shoves/blasts' falls;
              the log keeps ONE after-moves position per round, not the position at the instant each shot was fired, so a shot fired in an early step is compared with the final
              after-moves position as well; the per-step logs of the replay JSONs would allow a stricter version)
      class  no impact : the shot left the map ("out") or never exploded ("timeout")  -> reported separately, not in the shares
             static    : enemy start x == enemy after-moves x (it did not move, old and new are the same point) -> reported separately, not in the shares
             neither   : both d_old and d_new > THRESH (15 columns), or d_old == d_new
             new / old : the nearer of the two positions (and within THRESH of it)
    Shares are over the 'moving' shots = new + old + neither.
    FIX: the rule above compares every shot with the END-OF-ROUND position, which is wrong for a shot fired in an earlier step. It is kept below as old_rule() (history, and as the
    'aim' tally); the rule in force is classify_shot() (aim2 tally), see the block "AIM, FIRING-TIME RULE" further down.
(b) VARIETY OF THE FIRST ACTION: share of walk / jump / shot as the FIRST listed action of every move (round["order"][seat][0]); Shannon entropy in bits (max log2 3 = 1.585);
    the 6 full orders (walk>jump>shot ... shot>jump>walk) when the move lists all three actions; shorter moves are counted as 'short'.
(c) BOTH HIT: share of rounds in which both worms lost hp (as in rubrics.match_rubrics)."""
from __future__ import annotations
import json, math, os

THRESH = 15.0
CLASSES = ("new", "old", "neither", "static", "noimpact")                    # OLD rule classes (history)
CLASSES2 = ("fire", "led", "old", "neither", "static", "noimpact", "nopos")  # firing-time rule classes; nopos = round log without per-step positions (never in the shares)
MOVING2 = ("fire", "led", "old", "neither")                                     # shots at an enemy that moved in the round = the share base of the new rule
TRANS_KEYS = tuple(f"{a}>{b}" for a in CLASSES for b in CLASSES2)
ACTIONS = ("walk", "jump", "shot")
ORDERS = tuple(">".join(p) for p in ((a, b, c) for a in ACTIONS for b in ACTIONS for c in ACTIONS if len({a, b, c}) == 3))
LOG2_3 = math.log2(3)


def rounds_of(match): return match["rounds"] if isinstance(match, dict) else list(match)


def empty_tally():
    return {"rounds": 0, "both": 0, "shots": 0, "aim": dict.fromkeys(CLASSES, 0), "aim2": dict.fromkeys(CLASSES2, 0), "hit2": dict.fromkeys(CLASSES2, 0), "hitn": 0, "hitknown": 0, "trans": {}, "led_knock": 0, "first": dict.fromkeys(ACTIONS, 0), "orders": dict.fromkeys(ORDERS + ("short",), 0), "moves": 0, "mrounds": 0, "mboth": 0}


def old_rule(impact, e_start, e_after, thresh=THRESH):
    """OLD RULE (kept for history,. impact = [x, y, how]; e_start / e_after = the enemy's column at the start of the round / after its moves. -> one of CLASSES."""
    ix, _iy, how = impact
    if how in ("out", "timeout") or ix is None: return "noimpact"
    if e_start == e_after: return "static"
    d_old, d_new = abs(ix - (e_start + 0.5)), abs(ix - (e_after + 0.5))
    if min(d_old, d_new) > thresh or d_old == d_new: return "neither"
    return "new" if d_new < d_old else "old"


# ---------------------------------------------------------------- AIM, FIRING-TIME RULE)
def classify_shot(impact, p0, pf, pe, static=None, thresh=THRESH):
    """NEW RULE. p0 / pf / pe = the enemy's column at the START of the round / at the moment the shot is FIRED (after the moves of all steps up to and including the shot's step; moves resolve
    before shots inside a step) / at the END of the round. impact = [x, y, how]; distances d = |impact x - (column + .5)|. -> one of CLASSES2 (without 'nopos').
      noimpact : the shot left the map ('out') or never exploded ('timeout').                                   (checked first)
      static   : the enemy never moved in the round (static=True; default p0 == pf == pe).
      neither  : farther than THRESH (15) columns from ALL of p0, pf, pe.
      led      : pe != pf and d(pe) < d(pf) strictly  = nearer a position the enemy reached LATER than the firing step;
      old      : p0 != pf and d(p0) < d(pf) strictly  = nearer where the enemy used to stand, it had already moved away from it when the shot was fired;
      fire     : otherwise = nearest the firing position pf (hit where it stood then).
    TIE RULES: a tie between pf and p0 / pe goes to 'fire' (a shot is only called led / old when STRICTLY nearer to that position than to the firing position); a candidate position equal
    to pf (p0 == pf for old, pe == pf for led) is not a candidate; if both led and old are strictly nearer than pf, the nearer of pe / p0 wins and an exact tie between them is 'neither'."""
    ix, _iy, how = impact
    if how in ("out", "timeout") or ix is None: return "noimpact"
    if static is None: static = (p0 == pf == pe)
    if static: return "static"
    d0, df, de = abs(ix - (p0 + 0.5)), abs(ix - (pf + 0.5)), abs(ix - (pe + 0.5))
    if min(d0, df, de) > thresh: return "neither"
    led, old = pe != pf and de < df, p0 != pf and d0 < df
    if led and old: return "led" if de < d0 else "old" if d0 < de else "neither"
    return "led" if led else "old" if old else "fire"


def step_positions(rec):
    """Round record -> (P0, [after-moves x per step], [end-of-step x per step], end) as lists of [x_A, x_B], from rec['positions_by_step'] (new logs) or rec['steps'] (stored replays), else None."""
    pb = rec.get("positions_by_step")
    if pb: return pb["start"]["x"], [s["after_move"]["x"] for s in pb["steps"]], [s["after_blast"]["x"] for s in pb["steps"]], pb["end"]["x"]
    st = rec.get("steps")
    if st: return rec["start"]["x"], [s["after_move"]["x"] for s in st], [s["end"]["x"] for s in st], rec["end"]["x"]
    return None


def direct_damage(step, shot):
    """DIRECT blast damage of one fired shot of a step record on the enemy (0 if none; None if the step has no heights_mid): the shot's own blast, from the pre-blast positions (after the step's moves)
    and ground, same formula as par_sim.blast_many. Mine chain waves and the other shooter's blast are not attributed to this shot."""
    from crater.sim import BLASTS
    h = step.get("heights_mid")
    if h is None: return None
    e = 1 - shot["team"]; ix, iy, how = shot["impact"]
    if how not in ("ground", "worm", "fuse", "collision") or step["after_move"]["hp"][e] <= 0: return 0
    x = step["after_move"]["x"][e]; sp = BLASTS[shot["weapon"]]
    d = math.sqrt((x + 0.5 - ix) ** 2 + (h[x] + 1.0 - iy) ** 2)
    return max(1, round(sp["damage"] * (1.0 - d / sp["radius"]))) if d < sp["radius"] else 0


def shot_class2(rec, t):
    """Round record, seat t (shoots at 1-t) -> (class, damaged or None, old-rule class) of seat t's fired shot under the new rule; ('nopos', ..) when the log has no per-step positions."""
    sh = rec["shots"][t]; e = 1 - t
    old = old_rule(sh["impact"], rec["start"]["x"][e], rec["after_jump"]["x"][e])
    sp = step_positions(rec); n = sh.get("step")
    if sp is None or not n: return "nopos", None, old
    p0, mv, ends, pe_ = sp
    pf = mv[n - 1][e]; static = all(x[e] == p0[e] for x in mv) and all(x[e] == p0[e] for x in ends) and pe_[e] == p0[e]
    c = classify_shot(sh["impact"], p0[e], pf, pe_[e], static)
    dmg = None
    if rec.get("steps") and len(rec["steps"]) >= n and rec["steps"][n - 1].get("heights_mid") is not None: dmg = direct_damage(rec["steps"][n - 1], sh) > 0
    return c, dmg, old


def positions_by_step(rec):
    """The logging field built from a round record with 'steps' (what par_sim writes as rec['positions_by_step']; here for stored replays): {'start','steps':[{'step','after_move','after_blast'}],'end'}, each {'x': [A, B]}."""
    return {"start": {"x": list(rec["start"]["x"])}, "steps": [{"step": s["step"], "after_move": {"x": list(s["after_move"]["x"])}, "after_blast": {"x": list(s["end"]["x"])}} for s in rec["steps"]], "end": {"x": list(rec["end"]["x"])}}


def order_of(rec, t):
    o = (rec.get("order") or [None, None])[t] or (rec.get("actions") or [{}, {}])[t].get("order")
    return list(o) if o else None


def round_tally(rec, T=None):
    """One round record -> tally per seat {0: .., 1: ..} (counts only; add with add_tally). Seat t shoots at seat 1-t."""
    T = T or {0: empty_tally(), 1: empty_tally()}
    both = rec.get("damage", {}).get("A1", 0) > 0 and rec.get("damage", {}).get("B1", 0) > 0
    for t in (0, 1):
        x = T[t]; e = 1 - t; x["rounds"] += 1; x["both"] += 1 if both else 0
        sh = (rec.get("shots") or [None, None])[t]
        if sh and sh.get("fired"):
            x["shots"] += 1; c2, dmg, oc = shot_class2(rec, t); x["aim"][oc] += 1; x["aim2"][c2] += 1
            x["trans"][f"{oc}>{c2}"] = x["trans"].get(f"{oc}>{c2}", 0) + 1
            if dmg is not None: x["hitknown"] += 1; x["hitn"] += 1 if dmg else 0; x["hit2"][c2] += 1 if dmg else 0
            if c2 == "led" and rec.get("steps") and not any(st["kinds"][e] in ("walk", "jump") for st in rec["steps"][sh["step"]:]): x["led_knock"] += 1
        o = order_of(rec, t)
        if o:
            x["moves"] += 1; x["first"][o[0]] = x["first"].get(o[0], 0) + 1
            k = ">".join(o); x["orders"][k if k in ORDERS else "short"] += 1
    return T


def match_tally(match):
    """A match record -> {"kind": .., "seats": {0: tally, 1: tally}} (the per-game output; JSON friendly once keys are strings)."""
    T = {0: empty_tally(), 1: empty_tally()}
    for rec in rounds_of(match): round_tally(rec, T)
    T[0]["mrounds"], T[0]["mboth"] = T[0]["rounds"], T[0]["both"]          # match-level rounds / both-hit counted once (on seat 0) so a pool of both seats does not count a round twice
    return {"kind": match.get("kind") if isinstance(match, dict) else None, "seats": T}


def add_tally(a, b):
    """a += b (in place), returns a."""
    for k in ("rounds", "both", "shots", "moves", "mrounds", "mboth"): a[k] += b[k]
    for k in ("hitn", "hitknown", "led_knock"): a[k] += b.get(k, 0)
    for k in ("aim", "aim2", "hit2", "first", "orders", "trans"):
        for c, v in b.get(k, {}).items(): a[k][c] = a[k].get(c, 0) + v
    return a


def pool(tallies):
    out = empty_tally()
    for t in tallies: add_tally(out, t)
    return out


def entropy_bits(counts):
    n = sum(counts.values()); return abs(-sum(c / n * math.log2(c / n) for c in counts.values() if c)) if n else None


def shares(counts, keys):
    n = sum(counts.get(k, 0) for k in keys); return {k: (counts.get(k, 0) / n if n else None) for k in keys}, n


def summarize2(T):
    """Pooled tally -> new-rule numbers: shares over the shots at a moving enemy (fire / led / old / neither), static + noimpact shares, hit share (shots whose own blast damaged the enemy, over all
    fired shots with a known damage) and the damage-hit share per class, plus the transition table old-rule class -> new-rule class and the number of shots that changed class."""
    a = T["aim2"]; mv = sum(a[k] for k in MOVING2); pos = T["shots"] - a["nopos"]; tr = T["trans"]
    same = {"new": ("fire", "led"), "old": ("old",), "neither": ("neither",), "static": ("static",), "noimpact": ("noimpact",)}      # old class -> new classes that count as 'not changed'
    changed = sum(v for k, v in tr.items() if k.split(">")[1] not in same[k.split(">")[0]])
    return {"share": {k: (a[k] / mv if mv else None) for k in MOVING2}, "n_moving": mv, "static": a["static"], "noimpact": a["noimpact"], "nopos": a["nopos"], "shots": T["shots"],
            "static_share": a["static"] / (pos - a["noimpact"]) if pos - a["noimpact"] else None, "noimpact_share": a["noimpact"] / pos if pos else None,
            "hit_share": T["hitn"] / T["hitknown"] if T["hitknown"] else None, "hit_n": T["hitn"], "hit_known": T["hitknown"],
            "hit_by_class": {k: (T["hit2"][k] / a[k] if a[k] and T["hitknown"] else None) for k in CLASSES2 if k != "nopos"},
            "counts": dict(a), "hit_counts": dict(T["hit2"]), "trans": dict(tr), "changed_vs_old": changed, "led_knock": T["led_knock"]}


def summarize(T):
    """A pooled tally -> the numbers shown on the pages: aim shares, first-action shares, entropy, order shares, both-hit share (+ n for each)."""
    real, bt = (T["mrounds"], T["mboth"]) if T["mrounds"] else (T["rounds"], T["both"])
    a = T["aim"]; mv = a["new"] + a["old"] + a["neither"]; fs, nf = shares(T["first"], ACTIONS); os_, no = shares(T["orders"], ORDERS + ("short",))
    return {"aim": {"new": a["new"] / mv if mv else None, "old": a["old"] / mv if mv else None, "neither": a["neither"] / mv if mv else None, "n_moving": mv,
                    "static": a["static"], "noimpact": a["noimpact"], "shots": T["shots"], "static_share": a["static"] / (T["shots"] - a["noimpact"]) if T["shots"] - a["noimpact"] else None,
                    "noimpact_share": a["noimpact"] / T["shots"] if T["shots"] else None, "counts": dict(a)},
            "aim2": summarize2(T),
            "first": {"share": fs, "n": nf, "entropy": entropy_bits(T["first"]), "orders": os_, "n_orders": no},
            "both": {"v": bt / real if real else None, "n": real, "t": f"{bt}/{real} rounds"}}


def metric_cells(T):
    """Pooled tally -> {key: {"v", "n", "t"}} in the format of rubrics.metrics (review page / maps page columns): aimnew (share of 'new' among moving shots), firstent (entropy in bits, max 1.585)."""
    s = summarize(T); a = s["aim"]; f = s["first"]; c = a["counts"]
    t_aim = f"new {c['new']}, old {c['old']}, neither {c['neither']} (of {a['n_moving']} shots at a moving enemy); static {c['static']}, no impact {c['noimpact']}"
    t_first = ("walk {:.0f}%, jump {:.0f}%, shot {:.0f}% first".format(*[100 * (f["share"][k] or 0) for k in ACTIONS]) + (f"; H = {f['entropy']:.2f} bit of {LOG2_3:.2f}" if f["entropy"] is not None else "")) if f["n"] else ""
    return {"aimnew": {"v": c["new"] / a["n_moving"] if a["n_moving"] else None, "n": a["n_moving"], "t": t_aim},
            "firstent": {"v": f["entropy"], "n": f["n"], "t": t_first}}


AIM_RULE = ("Compared with the enemy position at the step the shot is fired (after the moves of steps up to and including it). at firing = nearest that position; led = nearer a position reached later; "
            f"old = nearer the round-start position; neither = >{THRESH:.0f} columns from all; damaged = shot's own blast damaged the enemy.")


def metric_cells2(T):
    """Pooled tally -> firing-time aim cells {key: {"v", "n", "t"}} for the pages: aimfire / aimled / aimold / aimneither (shares of the shots at a moving enemy), aimhit (damaged share of all fired shots),
    aimstatic, aimnoimp, aimchg (share of shots whose class differs from the old rule). Additive: metric_cells (old rule, key aimnew) is unchanged."""
    s = summarize2(T); a = s["share"]; c = s["counts"]; mv = s["n_moving"]; hb = s["hit_by_class"]
    pc = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"
    t_all = (f"at firing {c['fire']}, led {c['led']}, old {c['old']}, neither {c['neither']} (of {mv} shots at a moving enemy); static {c['static']}, no impact {c['noimpact']}; "
             f"damaged the enemy {s['hit_n']} of {s['hit_known']} shots")
    out = {k: {"v": a[k2], "n": mv, "t": t_all} for k, k2 in (("aimfire", "fire"), ("aimled", "led"), ("aimold", "old"), ("aimneither", "neither"))}
    out["aimhit"] = {"v": s["hit_share"], "n": s["hit_known"], "t": f"{s['hit_n']} of {s['hit_known']} fired shots damaged the enemy; damage share inside at firing {pc(hb['fire'])}, led {pc(hb['led'])}, old {pc(hb['old'])}, neither {pc(hb['neither'])}"}
    out["aimstatic"] = {"v": s["static_share"], "n": c["static"] + mv, "t": f"{c['static']} shots at an enemy that never moved that round (of {c['static'] + mv} with an impact)"}
    out["aimnoimp"] = {"v": s["noimpact_share"], "n": s["shots"] - s["nopos"], "t": f"{c['noimpact']} of {s['shots'] - s['nopos']} fired shots left the map or never exploded"}
    ntr = sum(s["trans"].values())
    out["aimchg"] = {"v": s["changed_vs_old"] / ntr if ntr else None, "n": ntr, "t": f"{s['changed_vs_old']} of {ntr} shots changed class against the old rule"}
    return out


# ---------------------------------------------------------------- many games: per map type, per seat, round 1, overall
def by_group(games):
    """games = [{"id", "kind", "seats": {0: tally, 1: tally}, "r1": {"first": {...}}?}] -> {"all": T, "seat0": T, "seat1": T, "kind": {name: T}, ...} pooled tallies."""
    out = {"all": empty_tally(), "seat": {0: empty_tally(), 1: empty_tally()}, "kind": {}}
    for g in games:
        k = out["kind"].setdefault(g.get("kind") or "?", empty_tally())
        for t in (0, 1):
            s = g["seats"][t] if t in g["seats"] else g["seats"][str(t)]
            add_tally(out["all"], s); add_tally(out["seat"][t], s); add_tally(k, s)
    return out


def round1_first(games_rounds):
    """games_rounds = [round lists] -> first-action counts over round index 1 only (both seats)."""
    c = dict.fromkeys(ACTIONS, 0)
    for rs in games_rounds:
        if not rs: continue
        for t in (0, 1):
            o = order_of(rs[0], t)
            if o: c[o[0]] += 1
    return c


def game_extra(match):
    """What the per-game summary stores: the tally per seat (keys '0','1'), the first-round first-action counts and the two summaries, JSON friendly."""
    m = match_tally(match); rs = rounds_of(match)
    pooled = pool(m["seats"].values())
    return {"kind": m["kind"], "seats": {str(t): m["seats"][t] for t in (0, 1)}, "r1_first": round1_first([rs]), "summary": summarize(pooled)}


def collect(paths):
    """Replay match JSON paths -> list of game_extra dicts with id (file stem); the data source of the pages and of dataset_publish."""
    out = []
    for p in paths:
        m = json.load(open(p)); g = game_extra(m); g["id"] = m.get("id") or os.path.basename(p)[:-5]; g["game_id"] = m.get("game_id"); g["end"] = (m.get("end") or {}).get("kind"); out.append(g)
    return out


def report(games):
    """List of game_extra dicts -> the numbers per overall / seat / map type / round 1 (summaries, JSON friendly)."""
    G = by_group(games)
    r1 = dict.fromkeys(ACTIONS, 0)
    for g in games:
        for k, v in g["r1_first"].items(): r1[k] += v
    n1 = sum(r1.values())
    return {"n_games": len(games), "overall": summarize(G["all"]), "seat": {str(t): summarize(G["seat"][t]) for t in (0, 1)}, "kind": {k: summarize(v) for k, v in sorted(G["kind"].items())},
            "round1": {"share": {k: (v / n1 if n1 else None) for k, v in r1.items()}, "n": n1, "entropy": entropy_bits(r1)}}


AIM2_COLUMNS = [("n", "shots at an enemy that moved (fire + led + old + neither)"), ("fire", "at firing position: nearest where the enemy stood when the shot was fired"),
                ("led", "led: nearest a position the enemy reached LATER than the firing step"), ("old", "old: nearest where the enemy stood at round start, it had moved away before firing"),
                ("neither", "neither: > 15 columns from all three positions (or a led/old tie)"), ("static", "static: enemy never moved in the round (share of shots that exploded)"),
                ("noimpact", "no impact: left the map / never exploded (share of fired shots)"), ("hit", "damaged the enemy: share of fired shots whose own blast damaged it (column distance ignores height)"),
                ("hit_fire", "damage-hit share inside class fire"), ("hit_led", "damage-hit share inside class led"), ("hit_old", "damage-hit share inside class old"), ("hit_neither", "damage-hit share inside class neither"),
                ("changed", "shots whose class differs from the old (end-of-round-ish) rule")]


def aim2_row(sm):
    """summarize()['aim2'] of one group -> flat dict for a page row (shares 0..1 or None; counts are ints)."""
    a, h = sm["share"], sm["hit_by_class"]
    return {"n": sm["n_moving"], "fire": a["fire"], "led": a["led"], "old": a["old"], "neither": a["neither"], "static": sm["static_share"], "noimpact": sm["noimpact_share"], "hit": sm["hit_share"],
            "hit_fire": h["fire"], "hit_led": h["led"], "hit_old": h["old"], "hit_neither": h["neither"], "changed": sm["changed_vs_old"], "shots": sm["shots"], "counts": sm["counts"], "trans": sm["trans"], "led_knock": sm["led_knock"]}


def aim2_page_data(rep):
    """report() output -> {"columns", "rows": {"all", "seat A", "seat B", "<kind>": ..}} = what the review / maps / main pages need for the new aim columns (part B hook; data only)."""
    rows = {"all": aim2_row(rep["overall"]["aim2"]), "seat A": aim2_row(rep["seat"]["0"]["aim2"]), "seat B": aim2_row(rep["seat"]["1"]["aim2"])}
    rows.update({k: aim2_row(v["aim2"]) for k, v in rep["kind"].items()})
    return {"rule": "firing-time)", "thresh": THRESH, "columns": AIM2_COLUMNS, "rows": rows}


KB_DATA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "kb", "crater15-data"))
SIDECAR = "rubrics_extra.json"


def teacher_paths(kb=KB_DATA):
    """All teacher games of the dataset (c15-llm-ds-* = 232, wave 1 c15-llm-wave1-* = 8; 240 in all) in the replay folder."""
    return sorted(os.path.join(kb, f) for f in os.listdir(kb) if f.endswith(".json") and f.startswith(("c15-llm-ds-", "c15-llm-wave1-")))


def side_paths(kb=KB_DATA):
    """The two older single games: the 5-round P1 sample (c15-llm-P1-s3005) and the cells game (c15-llm-cells-500001); reported next to the 240, not pooled with them."""
    return [os.path.join(kb, f) for f in ("c15-llm-P1-s3005.json", "c15-llm-cells-500001.json") if os.path.exists(os.path.join(kb, f))]


def write_sidecar(kb=KB_DATA, paths=None):
    """Per-game extras + the report -> <kb>/rubrics_extra.json (atomic). Called by dataset_publish; read by the status page."""
    games = collect(paths or teacher_paths(kb)); side = collect(side_paths(kb))
    obj = {"thresh": THRESH, "games": games, "report": report(games), "side": [{"id": g["id"], "kind": g["kind"], "summary": g["summary"]} for g in side]}
    p = os.path.join(kb, SIDECAR); tmp = p + ".tmp"; json.dump(obj, open(tmp, "w"), separators=(",", ":")); os.replace(tmp, p); return obj


def read_sidecar(kb=KB_DATA):
    p = os.path.join(kb, SIDECAR); return json.load(open(p)) if os.path.exists(p) else None


def status_section(sc, esc=None):
    """Sidecar dict (write_sidecar) -> HTML block for the status page (same look: plain table, glyph + hover text on every column head). '' when there is no sidecar yet."""
    import html
    E = esc or html.escape
    if not sc: return "<h2>Aim, first action, both hit</h2><p class=m>NOT COMPUTED YET: run python3 -m crater15.dataset_publish (or python3 -m crater15.rubrics_extra --write).</p>"
    try: GL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "glyphs.json")))
    except OSError: GL = {}
    ic = lambda k: f"<svg viewBox='0 0 16 16' width='14' height='14' fill='none' stroke='currentColor' stroke-width='1.4' stroke-linecap='round' stroke-linejoin='round' style='vertical-align:-2px;margin-right:3px'>{GL.get(k, '')}</svg>"
    pc = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"
    R = sc["report"]; th = sc.get("thresh", THRESH)
    tips = {"new": f"NEW position: the shot landed nearer to where the enemy stood AFTER its walk/jump than to where it stood at the START of the round (and within {th:.0f} columns of it) = leads the target. Share of shots at a moving enemy.",
            "old": f"OLD position: nearer the enemy's start-of-round position (within {th:.0f} columns) = aims at where the enemy used to be.",
            "neither": f"Neither: more than {th:.0f} columns from both positions, or equally far from both.",
            "static": "Static: the enemy did not move that round (old and new position are the same point), so the shot cannot tell old from new. Share of shots that exploded.",
            "noimp": "No impact: the shot left the map or never exploded. Share of all fired shots.",
            "first": "Share of walk / jump / shot as the FIRST listed action of a move (all moves).",
            "H": f"Shannon entropy of the first action in bits. Maximum log2(3) = {LOG2_3:.2f} (a third each); 0 = always the same.",
            "both": "Share of rounds in which BOTH worms lost hp (any source)."}
    rule = AIM_RULE
    th2 = lambda k, t, ico="": f"<th title=\"{E(t)}\">{ico}{k}</th>"
    hdr = ("<tr><th>group</th><th title='shots at an enemy that moved (at firing + led + old + neither)'>n shots</th>"
           + th2("at firing", "at firing = nearest the enemy position at the step the shot is fired. " + rule, ic("aim")) + th2("led", "led = nearer a position the enemy reached later than the firing step. " + rule, ic("lead"))
           + th2("old", "old = nearer the round-start position (the enemy had moved away before the shot). " + rule, ic("past")) + th2("neither", f"neither = more than {th:.0f} columns from all positions. " + rule)
           + th2("damaged", "damaged = share of fired shots whose own blast damaged the enemy (mine chain waves not attributed). " + rule, ic("bomb"))
           + th2("static", "static = the enemy never moved that round (share of the shots that exploded)") + th2("no impact", "no impact = the shot left the map or never exploded (share of fired shots)")
           + th2("changed", "share of shots whose class differs from the old rule (round-start vs end-of-moves position)")
           + f"<th title=\"{E(tips['first'])}\">{ic('mix')}first: walk / jump / shot</th><th title=\"{E(tips['H'])}\">H (bit)</th>"
           f"<th title=\"{E(tips['both'])}\">{ic('duel')}both hit</th><th title='rounds (n of the both-hit share)'>n rounds</th></tr>")
    def row(name, sm, cls=""):
        a, f, b = sm["aim"], sm["first"], sm["both"]; fs = f["share"]; r2 = aim2_row(sm["aim2"]) if "aim2" in sm else None
        if r2:
            tr = sum(r2["trans"].values()); aimc = (f"<td>{r2['n']}</td><td>{pc(r2['fire'])}</td><td>{pc(r2['led'])}</td><td>{pc(r2['old'])}</td><td>{pc(r2['neither'])}</td><td>{pc(r2['hit'])}</td>"
                                                    f"<td>{pc(r2['static'])}</td><td>{pc(r2['noimpact'])}</td><td>{pc(r2['changed'] / tr if tr else None)}</td>")
        else: aimc = "<td colspan=9>n/a (rerun dataset_publish)</td>"
        return (f"<tr{cls}><td>{E(name)}</td>{aimc}"
                f"<td>{pc(fs['walk'])} / {pc(fs['jump'])} / {pc(fs['shot'])}</td><td>{'n/a' if f['entropy'] is None else format(f['entropy'], '.2f')}</td><td>{pc(b['v'])}</td><td>{b['n']}</td></tr>")
    rows = "".join(row(k, v) for k, v in R["kind"].items()) + row(f"all {R['n_games']} games", R["overall"], " class=tot") + row("seat A", R["seat"]["0"]) + row("seat B", R["seat"]["1"])
    r1 = R["round1"]
    rows += f"<tr><td>round 1 only</td><td colspan=9></td><td>{pc(r1['share']['walk'])} / {pc(r1['share']['jump'])} / {pc(r1['share']['shot'])}</td><td>{'n/a' if r1['entropy'] is None else format(r1['entropy'], '.2f')}</td><td colspan=2>n = {r1['n']} moves</td></tr>"
    rows += "".join(row("sample: " + g["id"].replace("c15-llm-", ""), g["summary"]) for g in sc.get("side", []))
    o = R["overall"]["first"]["orders"]
    ords = ", ".join(f"{k.replace('>', ' &gt; ')} {pc(v)}" for k, v in sorted(o.items(), key=lambda kv: -(kv[1] or 0)))
    ov = R["overall"]["aim"]; oldn = "" if ov["new"] is None else f"{100 * ov['new']:.0f} / {100 * ov['old']:.0f} / {100 * ov['neither']:.0f}"
    return ("<h2>Aim (firing time), first action, both hit</h2>"
            f"<p class=m><b>Rule (firing time).</b> {E(rule)} Per fired shot with a landing point, measured on the stored round logs of the {R['n_games']} teacher games (no model call; code crater15/rubrics_extra.py). "
            "<b>static</b> (the enemy never moved) and <b>no impact</b> (left the map) are counted apart and are not in the at firing / led / old / neither shares; <b>damaged</b> is a share of all fired shots (column distance ignores height). "
            "First action = first of the move's listed actions (walk, jump or shot). Indicative: hover a column name for the rule.</p>"
            f"<p class=m style='opacity:.75'><i>Old rule (superseded, history only): new / old / neither = {oldn} % (round-start vs end-of-moves position only); the table below uses the firing-time rule.</i></p>"
            f"<details class=tgl id=rx-det style='margin:4px 0 8px'><summary style='display:inline-block;cursor:pointer;border:1px solid var(--l);border-radius:8px;padding:4px 12px;font:600 12px monospace;background:var(--s)'>Show / hide table</summary><table class=rx>{hdr}{rows}</table></details><p class=m>All 6 full orders and shorter moves (over all moves): {ords}.</p>")


if __name__ == "__main__":
    import sys
    r = write_sidecar() if "--write" in sys.argv else report(collect(teacher_paths()))
    print(json.dumps(r["report"] if "games" in r else r, indent=1))
