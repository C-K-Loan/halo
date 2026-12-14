"""Judge-model rubric items. A judge reads one move at a time (what the player
saw, its plan, its action, what happened) and answers a few yes/no questions.

    python -m crater.judge next --judge haiku-judge [--batch 10]   # prints items to judge
    python -m crater.judge answer --judge haiku-judge '<JSON list>'
    python -m crater.judge summary
    python -m crater.judge sample --player <name> [--n 72]      # fixed, seeded selection of written plans (ids stored in runs-judge/samples)
    python -m crater.judge run --player <name> [--n 72]         # both judges (haiku + sonnet, same GUIDE v3) via headless claude -p; resumable
    python -m crater.judge status                               # per player: plans available, sampled, judged by each judge

Verdicts live in runs-judge/<judge>.json. Use at least two judges and read the
agreement figure before trusting any of these numbers.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from .protocol import describe_event
from .sim import RULES_VERSION, State, apply_action

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(HERE, "runs")
OUT = os.path.join(HERE, "runs-judge")
ITEMS = ("accounts_for_wind", "grounded_facts", "corrects_after_miss", "target_justified", "notices_own_risk")
# v1 asked plan_matches_action (no signal: 53 of 54 yes) and a vague uses_last_result (kappa 0.45).
# v2 asked cites_last_landing (kappa 0.85 but applied to 4 of 54 moves). v3 swaps it for four plan-quality items.
VERSION = 3
RISK_COLUMNS = 10      # an own worm this close to the landing point counts as "at risk"

GUIDE = """You are judging moves in Crater, a turn-based artillery game. For each item you see what the player
knew, the plan it wrote, the action it took, and what happened. Judge the PLAN, not the outcome: a sound
plan can still miss.

Angles: 0 = right, 90 = straight up, 180 = left. Positive wind blows right, negative blows left.
Grenades ignore wind. x runs from 0 (left) to 119 (right). Worm positions shown are from before the move.

Answer five questions per item with true, false or null (null = does not apply):
- accounts_for_wind: does the plan read the wind direction correctly and adjust for it?
  null if the weapon ignores wind (grenade, teleport, skip) or the plan does not mention wind.
- grounded_facts: are all the game facts the plan states correct? Check every column, HP, wind value, worm id and
  left/right relation in the plan against the facts shown. true = all correct. false = at least one is wrong.
  null = the plan states no checkable fact.
- corrects_after_miss: only when the EARLIER MISS line says yes. true = the plan names a concrete change and ties it
  to an earlier shot (for example: more power than last time, lower angle because the last one flew long, switching
  weapon because the bazooka was blocked). false = no such change, or no reference to an earlier shot.
  null = the EARLIER MISS line says no.
- target_justified: true = the plan names its target and gives a reason for picking it (nearest, lowest HP,
  can be killed, exposed, only one in reach, and so on). false = no target named, or a target with no reason.
  null = the action does not attack (teleport or skip).
- notices_own_risk: only when the OWN WORMS NEAR LANDING line lists a worm. true = the plan mentions the danger to
  its own worm(s), or says how it avoids hurting them. false = it does not.
  null = the OWN WORMS NEAR LANDING line says none.

Reply with one JSON list and nothing else, one object per item, in order:
[{"id": "<id>", "accounts_for_wind": true, "grounded_facts": true, "corrects_after_miss": null,
  "target_justified": false, "notices_own_risk": null}, ...]"""


def _missed(ev, team_ids) -> bool:
    """An attacking shot that took no HP from the other team."""
    if ev is None or ev.get("weapon") in ("teleport", "skip"):
        return False
    return not any(k not in team_ids for k in ev.get("damage", {}))


def items() -> list:
    """Every model move that carries a plan, from every recorded match under the current rules.
    `applies` marks the items whose null is decided by the game record, not by the judge."""
    out = []
    for path in sorted(glob.glob(os.path.join(RUNS, "*", "*.json"))):
        with open(path) as f:
            m = json.load(f)
        if m.get("rules") != RULES_VERSION:
            continue
        state = State.from_dict(m["start"])
        team_ids = {w.id for w in state.worms if w.team == m["team"]}
        prev, prev_by = None, {}                       # this team's previous event; each worm's previous event
        for ev in m["state"]["log"]:
            act = ev["action"]
            mine = state.team == m["team"]
            if mine and act.get("plan"):
                me = state.active()
                worms = "; ".join(f"{w.id} {'own' if w.team == m['team'] else 'enemy'} x={w.x} hp={w.hp}"
                                  for w in state.alive())
                same = prev_by.get(me.id)
                miss = _missed(prev, team_ids) or _missed(same, team_ids)
                lands = [i[0] for i in ev.get("impacts", []) if i[2] != "out"]
                near = sorted((min(abs(w.x + 0.5 - x) for x in lands), w.id) for w in state.alive(m["team"])
                              if lands and min(abs(w.x + 0.5 - x) for x in lands) <= RISK_COLUMNS)
                risk = ", ".join(f"{i} ({d:.0f} columns away)" for d, i in near) or "none"
                out.append({"id": f"{m['id']}:{ev['turn']}", "player": m["name"],
                            "applies": {"corrects_after_miss": miss, "notices_own_risk": bool(near)},
                            "text": (f"Active worm {me.id} at x={me.x}. Wind {state.wind:+d}. Worms: {worms}.\n"
                                     f"Previous shot by this team: {describe_event(prev) if prev else 'none'}\n"
                                     f"Previous shot by this same worm: {describe_event(same) if same else 'none'}\n"
                                     f"EARLIER MISS: {'yes' if miss else 'no'}\n"
                                     f"PLAN: {act['plan']}\n"
                                     f"ACTION: {json.dumps({k: v for k, v in act.items() if k != 'plan'})}\n"
                                     f"RESULT: {describe_event(ev)}\n"
                                     f"OWN WORMS NEAR LANDING: {risk}")})
            if mine:
                prev = ev
                prev_by[ev["worm"]] = ev
            apply_action(state, act)
    out += shot_items()
    return out


def shot_items() -> list:
    """Written plans from shot evaluations (rows saved with a `plan`; older sessions did not keep it). Rebuilds the position text from the suite."""
    from .shots import build, SUITES  # noqa: F401
    from .protocol import describe_event as de
    out = []
    for path in sorted(glob.glob(os.path.join(HERE, "runs-shots", "*.json"))):
        try:
            d = json.load(open(path))
        except (ValueError, OSError):
            continue
        rows = [r for r in d.get("rows", []) if isinstance(r, dict) and r.get("plan")]
        if not rows or not isinstance(d.get("suite"), int):
            continue
        pos = {p["id"]: p for p in build(d["suite"], d["n"])}
        for r in rows:
            q = pos.get(r["id"])
            if q is None or not isinstance(r.get("action"), dict):
                continue
            state = State.from_dict(q["state"]); me = state.active(); team = state.team
            worms = "; ".join(f"{w.id} {'own' if w.team == team else 'enemy'} x={w.x} hp={w.hp}" for w in state.alive())
            act = dict(r["action"]); act["plan"] = r["plan"]
            after = state.copy(); ev = apply_action(after, act)
            lands = [i[0] for i in ev.get("impacts", []) if i[2] != "out"]
            near = sorted((min(abs(w.x + 0.5 - x) for x in lands), w.id) for w in state.alive(team) if lands and min(abs(w.x + 0.5 - x) for x in lands) <= RISK_COLUMNS)
            risk = ", ".join(f"{i} ({dd:.0f} columns away)" for dd, i in near) or "none"
            out.append({"id": f"shot:{d['name']}:{r['id']}", "player": d["name"], "applies": {"corrects_after_miss": False, "notices_own_risk": bool(near)},
                        "text": (f"Active worm {me.id} at x={me.x}. Wind {state.wind:+d}. Worms: {worms}.\nPrevious shot by this team: none\nPrevious shot by this same worm: none\n"
                                 f"EARLIER MISS: no\nPLAN: {r['plan']}\nACTION: {json.dumps({k: v for k, v in act.items() if k != 'plan'})}\nRESULT: {de(ev)}\nOWN WORMS NEAR LANDING: {risk}")})
    return out


JUDGES = {"judge-haiku": "claude-haiku-5-5", "judge-sonnet": "claude-sonnet-5-5"}
SAMPLES = os.path.join(OUT, "samples")


def sample(player: str, n: int = 72, seed: int = 72, its=None) -> list:
    """Same rule for everyone: the player's written plans sorted by id; all of them when there are <= n, else a seeded sample of n.
    Ids of an existing sample file win (Haiku's earlier 72 stay the sample). The id list is stored."""
    import random
    path = os.path.join(SAMPLES, f"{player}.json")
    if os.path.exists(path):
        return json.load(open(path))["ids"]
    ids = sorted(i["id"] for i in (its if its is not None else items()) if i["player"] == player)
    if not ids:
        return []
    if player == "haiku":                                   # keep the 72 turns the first judge round already covered
        done = _load("judge-haiku")
        have = [i for i in ids if i in done]
        if have:
            ids = have
    pick = ids if len(ids) <= n else sorted(random.Random(f"{seed}-{player}").sample(ids, n))
    os.makedirs(SAMPLES, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"player": player, "n": n, "seed": seed, "available": len(ids), "rule": "sorted ids; all if <= n else random.Random('<seed>-<player>').sample", "ids": pick}, f)
    return pick


def record(judge: str, reply: str, todo: list) -> int:
    done = _load(judge)
    valid = {i["id"]: i["applies"] for i in todo}
    start, end = reply.find("["), reply.rfind("]")
    rows = json.loads(reply[start:end + 1])
    n_ok = 0
    for r in rows:
        if isinstance(r, dict) and r.get("id") in valid:
            done[r["id"]] = {k: (r.get(k) if r.get(k) in (True, False) and valid[r["id"]].get(k, True) else None) for k in ITEMS}
            n_ok += 1
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{judge}.v{VERSION}.json"), "w") as f:
        json.dump(done, f)
    return n_ok


def _ask(model: str, batch: list, timeout: int = 300) -> str:
    import subprocess, tempfile
    prompt = "Judge these items.\n\n" + "\n".join(f"--- id: {i['id']}\n{i['text']}\n" for i in batch)
    with tempfile.TemporaryDirectory() as cwd:
        r = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--system-prompt", GUIDE, "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                            "--no-session-persistence", "--setting-sources", "", "--disable-slash-commands", "--max-turns", "2"],
                           input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    return r.stdout


def run(player: str, n: int = 72, batch: int = 10, procs: int = 2, judges=None, ask=_ask) -> dict:
    """Judge the player's sampled plans with every judge (resumable, verdicts cached per item). Returns counts."""
    from concurrent.futures import ThreadPoolExecutor
    its = items(); by = {i["id"]: i for i in its}
    ids = sample(player, n, its=its)
    out = {"player": player, "sample": len(ids), "calls": 0, "recorded": {}}
    jobs = []
    for jn, model in (judges or JUDGES).items():
        done = _load(jn)
        todo = [by[i] for i in ids if i in by and i not in done]
        jobs += [(jn, model, todo[k:k + batch]) for k in range(0, len(todo), batch)]
    def one(job):
        jn, model, b = job
        for _ in range(2):
            try:
                return jn, b, record(jn, ask(model, b), b)
            except Exception:
                continue
        return jn, b, 0
    # one writer at a time per judge file: run batches of one judge sequentially, judges in parallel
    from collections import defaultdict
    per = defaultdict(list)
    for j in jobs:
        per[j[0]].append(j)
    def chain(jl):
        return [one(j) for j in jl]
    with ThreadPoolExecutor(max_workers=max(1, min(procs, len(per) or 1))) as ex:
        for res in ex.map(chain, list(per.values())):
            for jn, b, k in res:
                out["calls"] += 1; out["recorded"][jn] = out["recorded"].get(jn, 0) + k
    return out


def _load(judge):
    path = os.path.join(OUT, f"{judge}.v{VERSION}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def verdicts() -> dict:
    tail = f".v{VERSION}.json"
    return {os.path.basename(p)[:-len(tail)]: json.load(open(p))
            for p in sorted(glob.glob(os.path.join(OUT, "*" + tail)))}


def kappa(pairs: list):
    """Cohen's kappa over (a, b) answer pairs, with null as its own category. None when undefined."""
    n = len(pairs)
    cats = {x for p in pairs for x in p}
    po = sum(x == y for x, y in pairs) / n
    pe = sum((sum(x == c for x, _ in pairs) / n) * (sum(y == c for _, y in pairs) / n) for c in cats)
    return None if pe >= 1 else round((po - pe) / (1 - pe), 2)


def summary() -> dict:
    """Per player: the yes-rate of each item (over the moves where it applies), per judge, plus
    how often two judges gave the same answer."""
    its = items()
    all_items = {i["id"]: i["player"] for i in its}
    applies = {i["id"]: i["applies"] for i in its}
    vs = verdicts()
    players = {}
    for judge, v in vs.items():
        for iid, row in v.items():
            p = all_items.get(iid)
            if p is None:
                continue
            for k in ITEMS:
                if row.get(k) is not None:
                    c = players.setdefault(p, {}).setdefault(judge, {}).setdefault(k, [0, 0])
                    c[0] += bool(row[k])
                    c[1] += 1
    rates = {p: {j: {k: round(c[0] / c[1], 3) for k, c in d.items()} for j, d in js.items()}
             for p, js in players.items()}
    counts = {p: {j: {k: c[1] for k, c in d.items()} for j, d in js.items()} for p, js in players.items()}
    agree = {}
    names = sorted(vs)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            for k in ITEMS:
                both = [(vs[names[a]][i].get(k), vs[names[b]][i].get(k)) for i in vs[names[a]]
                        if i in vs[names[b]] and applies.get(i, {}).get(k, True)]
                if both:
                    agree.setdefault(f"{names[a]} vs {names[b]}", {})[k] = {
                        "n": len(both), "same": round(sum(x == y for x, y in both) / len(both), 3),
                        "kappa": kappa(both)}
    return {"judged": {j: len(v) for j, v in vs.items()}, "items": len(all_items), "rates": rates, "counts": counts, "agreement": agree}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("next")
    n.add_argument("--judge", required=True)
    n.add_argument("--batch", type=int, default=10)
    a_ = sub.add_parser("answer")
    a_.add_argument("--judge", required=True)
    a_.add_argument("reply")
    sub.add_parser("summary")
    sub.add_parser("status")
    for nm in ("sample", "run"):
        q = sub.add_parser(nm); q.add_argument("--player", required=True); q.add_argument("--n", type=int, default=72)
    a = ap.parse_args()
    if a.cmd == "sample":
        ids = sample(a.player, a.n); print(json.dumps({"player": a.player, "sampled": len(ids)})); return
    if a.cmd == "run":
        print(json.dumps(run(a.player, a.n))); return
    if a.cmd == "status":
        its = items(); st = {}
        for i in its:
            st.setdefault(i["player"], {"plans": 0})["plans"] += 1
        for pl in st:
            ids = sample(pl, 72, its=its) if False else (json.load(open(os.path.join(SAMPLES, pl + ".json")))["ids"] if os.path.exists(os.path.join(SAMPLES, pl + ".json")) else [])
            st[pl]["sampled"] = len(ids)
            for jn in JUDGES:
                d = _load(jn); st[pl][jn] = sum(1 for i in its if i["player"] == pl and i["id"] in d)
        print(json.dumps(st, indent=1)); return
    if a.cmd == "summary_":
        pass
    if a.cmd == "summary":
        print(json.dumps(summary()))
        return
    done = _load(a.judge)
    todo = [i for i in items() if i["id"] not in done]
    if a.cmd == "next":
        if not todo:
            print("NOTHING LEFT TO JUDGE")
            return
        print(GUIDE + f"\n\n{len(todo)} items left. This batch:\n")
        for i in todo[:a.batch]:
            print(f"--- id: {i['id']}\n{i['text']}\n")
        return
    valid = {i["id"]: i["applies"] for i in todo}
    start, end = a.reply.find("["), a.reply.rfind("]")
    rows = json.loads(a.reply[start:end + 1])
    n_ok = 0
    for r in rows:
        if isinstance(r, dict) and r.get("id") in valid:
            done[r["id"]] = {k: (r.get(k) if r.get(k) in (True, False) and valid[r["id"]].get(k, True) else None)
                             for k in ITEMS}
            n_ok += 1
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{a.judge}.v{VERSION}.json"), "w") as f:
        json.dump(done, f)
    print(f"Recorded {n_ok} verdicts. {len(todo) - n_ok} items left.")


if __name__ == "__main__":
    main()
