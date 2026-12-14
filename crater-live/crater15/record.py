#!/usr/bin/env python3
"""Record bot-vs-bot Crater 1.5 matches for the replay page. CPU only, no model call.
  python3 -m crater15.record            (new ORDER matches only; --all also re-records the 4 legacy ones) writes crater15/matches/<id>.json (+ a copy in results/crater15_dataset_games/ and its index.json)
Bots: naive = the plain oracle (enemy assumed to stay), robust = the predictor 'fix' (policies.py), optional aim noise. Slice A: no best_action_parallel."""
from __future__ import annotations
import json, os, random, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, policies as Q, prompt as Pr, parse

HERE = os.path.dirname(os.path.abspath(__file__))
KB = os.path.normpath(os.path.join(HERE, "..", "research", "kb", "crater15-data"))
# (id, policy, noise, seed, order mode): order None = the first version (JSON actions, fixed walk | jump | shot slots; these 4 were recorded before the ORDER rule and stay as they are)
OLD_MATCHES = [("c15-naive-s3005", "naive", 0.0, 3005, None), ("c15-naive-noisy25-s3005", "naive", 25.0, 3005, None), ("c15-robust-s3005", "robust", 0.0, 3005, None),
               ("c15-robust-noisy25-s3005", "robust", 25.0, 3005, None)]
MATCHES = [("c15-order-randorder-s3005", "naive", 0.0, 3005, "random"), ("c15-order-scoot-s3005", "naive", 0.0, 3005, "scoot"),
           ("c15-order-fixed-s3005", "naive", 0.0, 3005, "fixed"), ("c15-order-randorder-s3011", "naive", 0.0, 3011, "random"),
           ("c15-order-scoot-s3011", "naive", 0.0, 3011, "scoot")]


def play(mid, policy, noise, seed, order=None, cap=P.CAP_ROUNDS):
    g = P.Game(seed, cap); s0 = g.s
    meta = {"id": mid, "seed": seed, "cap": cap, "policy": policy, "order_mode": order or "legacy", "noise_sd": noise, "collide_r": P.COLLIDE_R, "kind": s0.kind, "names": ["A1", "B1"],
            "heights0": s0.heights[:], "mines0": list(s0.mines), "crates0": list(s0.crates), "worms0": [[w.id, w.x, w.hp] for w in s0.worms],
            "note": "bot vs bot; log text is as team A (A1 = You) sees it"}
    rngs = [random.Random(seed * 7 + t) for t in (0, 1)]; chosen = []
    while not g.end:
        acts, flags = [], []
        for t in (0, 1):
            if order:
                a, fl = Q.choose_ordered(policy, g.s, t, order, noise, rngs[t])
                r = parse.parse_reply(P.view(g.s, t), "\\boxed{" + parse.to_compact(a) + "}", grammar="compact")     # the bots answer in the new compact grammar
            else:
                a, fl = Q.choose(policy, g.s, t, noise, rngs[t])
                r = parse.parse_reply(P.view(g.s, t), "\\boxed{" + json.dumps(a) + "}")
            assert r["action"], (mid, r)
            acts.append(r); flags.append(fl)
        rec = g.step(acts)
        if rec: rec["bot_flags"] = flags; rec["text"] = Pr.describe_round(rec, 0, cap)
    meta.update(rounds=g.rounds, end=g.end)
    return meta


def main():
    os.makedirs(os.path.join(HERE, "matches"), exist_ok=True); os.makedirs(KB, exist_ok=True); idx = []
    allm = (OLD_MATCHES if "--all" in sys.argv else []) + MATCHES
    for mid, pol, noise, seed, order in allm:
        t0 = time.time(); m = play(mid, pol, noise, seed, order)
        for d in (os.path.join(HERE, "matches"), KB): json.dump(m, open(os.path.join(d, mid + ".json"), "w"), separators=(",", ":"))
        idx.append({"id": mid, "policy": pol, "order": order or "legacy", "noise": noise, "seed": seed, "rounds": len(m["rounds"]), "end": m["end"]["kind"], "winner": m["end"]["winner"]})
        print(mid, len(m["rounds"]), "rounds", m["end"]["kind"], "winner", m["end"]["winner"], f"{time.time() - t0:.1f}s")
    old = [] if "--all" in sys.argv else [e for e in json.load(open(os.path.join(KB, "index.json"))) if e["id"] not in {i["id"] for i in idx}] if os.path.exists(os.path.join(KB, "index.json")) else []
    json.dump(old + idx, open(os.path.join(KB, "index.json"), "w"), indent=1)


if __name__ == "__main__": main()
