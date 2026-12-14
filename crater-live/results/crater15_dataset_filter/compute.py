"""Filter-table computation (imported by filter_table.py). Pure CPU on moves_cache.json (written by extract.py from the stored logs)."""
import json, math, os, collections
HERE = os.path.dirname(os.path.abspath(__file__)); TYPES = [f"T{i}" for i in range(1, 9)]
TARGET = 2180
# nothing hard-coded. Games played per type = ACTIVE games of the manifest (finished, kept or not) minus the struck maps (results/struck_maps.json);
# cost per game = spent_usd / active games from run/state.json. info(mode) is the single source for every count the filter page prints.
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
DIRS = {"sim": "crater15_dataset", "alt": "crater15_dataset_alt"}
STRUCK = {x["id"] for x in json.load(open(os.path.join(ROOT, "results", "struck_maps.json")))["struck"]}
def info(mode):
    d = os.path.join(ROOT, "results", DIRS[mode]); man = json.load(open(os.path.join(d, "manifest.json"))); st = json.load(open(os.path.join(d, "run", "state.json")))
    act = [g for g in man["games"] if g.get("status") == "active"]; played = collections.Counter(g["kind_id"] for g in act if g["id"] not in STRUCK)
    return {"active": len(act), "struck_active": sorted(g["id"] for g in act if g["id"] in STRUCK), "played": len(act) - sum(1 for g in act if g["id"] in STRUCK), "played_by_type": dict(played),
            "spent_usd": st["spent_usd"], "usd_per_game": st["spent_usd"] / len(act)}
INFO = {m: info(m) for m in ("sim", "alt")}; PER_GAME_USD = {m: round(INFO[m]["usd_per_game"], 5) for m in INFO}
RULES = ["F0", "F1", "F2", "N1", "N2", "F3", "G1", "G2", "F1+G2"]; VARIANTS = ["asis", "excl", "cap"]
VNAME = {"asis": "T8 as is", "excl": "T8 excluded", "cap": "T8 capped"}
RNAME = {"N1": "N1 drop net-negative shots (self-damage > enemy damage)", "N2": "N2 = N1 + drop shots off the map", "F0": "F0 no filter (reference)", "F1": "F1 drop own-shot self-damage", "F2": "F2 = F1 + drop shots off the map", "F3": "F3 = F2 + drop shots > 15 columns from the enemy",
         "G1": "G1 drop games with loser self-share > 50%", "G2": "G2 drop games with loser self-share > 75%", "F1+G2": "F1 + G2"}
ROLES = {"sim": ("A1", "B1"), "alt": ("first", "second")}

def row_ok(rule, mv):
    f1 = mv["sd"] == 0; f2 = f1 and not mv["out"]; f3 = f2 and not mv["far"]       # far None (no log) counts as not far = kept
    n1 = not (mv["sd"] > mv["dl"]); n2 = n1 and not mv["out"]
    return {"F0": True, "F1": f1, "F2": f2, "N1": n1, "N2": n2, "F3": f3, "G1": True, "G2": True, "F1+G2": f1}[rule]
def game_ok(rule, g): return not (rule == "G1" and g["share"] > .5 or rule in ("G2", "F1+G2") and g["share"] > .75)
def gnum(g): return int(g["id"].split("-g")[1])

def apply_rule(games, rule):
    """-> list of (game, [kept moves]) for games with >= 1 kept row"""
    out = []
    for g in games:
        if not game_ok(rule, g): continue
        mv = [m for m in g["moves"] if row_ok(rule, m)]
        if mv: out.append((g, mv))
    return out

def variant(sel, v):
    if v == "asis": return sel
    if v == "excl": return [x for x in sel if x[0]["type"] != "T8"]
    rows = collections.Counter()
    for g, mv in sel: rows[g["type"]] += len(mv)
    cap = 0.5 * sum(rows[t] for t in TYPES[:7]) / 7
    out = [x for x in sel if x[0]["type"] != "T8"]; cum = 0
    for g, mv in sorted((x for x in sel if x[0]["type"] == "T8"), key=lambda x: gnum(x[0])):
        if cum + len(mv) > cap: break               # deterministic: whole games in game-number order, stop at the first that would pass the cap
        out.append((g, mv)); cum += len(mv)
    return out

def entropy(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values() if v) if n else 0.0

def stats(sel):
    mv = [m for _, ms in sel for m in ms]; n = len(mv)
    bt = collections.Counter(); br = collections.Counter(); gt = collections.Counter(); fa = collections.Counter()
    for g, ms in sel:
        bt[g["type"]] += len(ms); gt[g["type"]] += 1
        for m in ms: br[m["role"]] += 1; fa[m["first"]] += 1
    f = lambda k: sum(m[k] for m in mv)
    top = [(a, round(c / n, 3)) for a, c in fa.most_common(3)] if n else []
    return {"rows": n, "games": len(sel), "by_type": {t: bt[t] for t in TYPES}, "games_by_type": {t: gt[t] for t in TYPES}, "by_role": dict(br), "updates": round(n * 3 / 32, 1),
            "own_hit": round(f("hit") / n, 4) if n else None, "selfdmg_rate": round(sum(m["sd"] > 0 for m in mv) / n, 4) if n else None, "netneg_rate": round(sum(m["sd"] > m["dl"] for m in mv) / n, 4) if n else None, "out_rate": round(f("out") / n, 4) if n else None,
            "far_rate": round(sum(bool(m["far"]) for m in mv) / n, 4) if n else None, "first_entropy": round(entropy(fa), 3) if n else None, "first_top3": top,
            "retried": round(f("retried") / n, 4) if n else None, "rows_per_game": round(n / len(sel), 2) if sel else None}

def refill(mode, sel_asis_rows_by_type, st, v):
    """Per-type refill to TARGET rows. targets: asis equal (TARGET/8 each); excl equal over T1..T7 (TARGET/7), T8 none; cap T1..T7 x each and T8 x/2 (7x + x/2 = TARGET). Yield per played game = rows of the rule (T8 as is) / games played of that type (manifest)."""
    if v == "asis": tg = {t: TARGET / 8 for t in TYPES}
    elif v == "excl": tg = {t: (TARGET / 7 if t != "T8" else 0) for t in TYPES}
    else: x = TARGET / 7.5; tg = {t: (x if t != "T8" else x / 2) for t in TYPES}
    per = {}; tot = 0.0; stuck = []
    for t in TYPES:
        have = st["by_type"][t]; need = max(0.0, tg[t] - have); y = sel_asis_rows_by_type[t] / INFO[mode]["played_by_type"][t]
        if need and y <= 0: per[t] = None; stuck.append(t); continue
        gms = need / y if need else 0.0; per[t] = {"target": round(tg[t], 1), "have": have, "need_rows": round(need, 1), "yield_per_game": round(y, 3), "games": round(gms, 1)}; tot += gms
    allrows = sum(sel_asis_rows_by_type[t] for t in TYPES if tg[t] > 0); nt = sum(1 for t in TYPES if tg[t] > 0)
    pooled = max(0.0, TARGET - st["rows"]) / (allrows / sum(INFO[mode]["played_by_type"][t] for t in TYPES if tg[t] > 0)) if allrows else None
    return {"per_type": per, "games_per_type_sum": round(tot, 1), "cost_usd": round(tot * PER_GAME_USD[mode], 3), "games_pooled": round(pooled, 1) if pooled is not None else None, "cost_pooled_usd": round(pooled * PER_GAME_USD[mode], 3) if pooled is not None else None, "stuck": stuck}

def t8_block(games):
    t8 = [g for g in games if g["type"] == "T8"]; oth = [g for g in games if g["type"] != "T8"]
    def base(gs):
        mv = [m for g in gs for m in g["moves"]]; n = len(mv)
        return {"games": len(gs), "rows": n, "selfdmg": sum(m["sd"] > 0 for m in mv) / n, "out": sum(m["out"] for m in mv) / n, "far": sum(bool(m["far"]) for m in mv) / n, "hit": sum(m["hit"] for m in mv) / n,
                "retried": sum(m["retried"] for m in mv) / n, "games_gt50": sum(g["share"] > .5 for g in gs), "games_gt75": sum(g["share"] > .75 for g in gs),
                "clean": sum(1 for m in mv if m["sd"] == 0 and not m["out"] and not m["far"]) / n, "first_entropy": entropy(collections.Counter(m["first"] for m in mv))}
    surv = {}
    for r in RULES:
        sel = [x for x in apply_rule(t8, r)]; mv = [m for _, ms in sel for m in ms]; n = len(mv) or 1
        surv[r] = {"rows": len(mv), "games": len(sel), "hit": sum(m["dl"] > 0 for m in mv) / n, "anyself": sum(m["sd"] > 0 for m in mv) / n, "netneg": sum(m["sd"] > m["dl"] for m in mv) / n}
    return {"t8": base(t8), "t1_t7": base(oth), "survive": surv}

def compute():
    d = json.load(open(os.path.join(HERE, "moves_cache.json"))); res = {"meta": {"target": TARGET, "usd_per_game": PER_GAME_USD, "info": INFO}, "modes": {}}
    for mode in ("sim", "alt"):
        games = [g for g in d["games"] if g["mode"] == mode and g["id"] not in STRUCK]; M = {"table": {}, "t8": t8_block(games), "roles": ROLES[mode]}
        M["games_total"] = INFO[mode]["played"]; M["info"] = {**INFO[mode], "kept_games": len(games), "games_with_rows": sum(1 for g in games if g["moves"]), "rows_f0": sum(len(g["moves"]) for g in games)}
        for r in RULES:
            sel0 = apply_rule(games, r); st0 = stats(sel0)
            for v in VARIANTS:
                st = stats(variant(sel0, v)); st["refill"] = refill(mode, st0["by_type"], st, v); M["table"][f"{r}|{v}"] = st
        res["modes"][mode] = M
    return res
if __name__ == "__main__":
    r = compute()
    for m in ("sim", "alt"):
        print("==", m)
        for k, s in r["modes"][m]["table"].items(): print(f"{k:12s} rows {s['rows']:5d} games {s['games']:3d} T8 {s['by_type']['T8']:4d} sd {s['selfdmg_rate']} hit {s['own_hit']} refill {s['refill']['games_per_type_sum']} ${s['refill']['cost_usd']} pooled {s['refill']['games_pooled']}")
        print(json.dumps(r["modes"][m]["t8"], indent=0)[:1500])
