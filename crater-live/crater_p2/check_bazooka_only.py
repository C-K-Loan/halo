#!/usr/bin/env python3
"""Check of crater_p2/bazooka_only.py: bot:naive:12 vs bot:naive:12 over N maps (cap 15) inside the context. Asserts: no grenade shot in the engine log, the A-seat prompt (file v5 head + builder observation) has no grenade/AMMO/fuse/Limited word,
a grenade box is an invalid move, a bazooka box is valid, state restored afterwards. usage: python3 crater_p2/check_bazooka_only.py [N]"""
import os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); C = os.path.normpath(os.path.join(HERE, "..")); sys.path[:0] = [C, os.path.join(C, "tools"), os.path.join(C, "tools", "game_score"), HERE]
from bazooka_only import bazooka_only
from crater15 import par_sim as PS, prompt as Pr, parse, policies as Q
import game_score_p3p4 as G3
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12; MARK = "Observation:\n"; head, _ = G3.load_static(os.path.join(C, "results/prompts/aim-prompt-v5-bazooka-only.txt")); bad = []; gren = 0; shots = 0; hist = 0
tpl = Pr.load_template(os.path.join(C, "crater15/templates/P1.txt"))
with bazooka_only(), PS.rules():
    for seed in range(3000, 3000 + N):
        g = PS.Game(seed, cap=15); r = 0
        while g.end is None and r < 15:
            for seat in (0, 1):
                t = G3.splice(Pr.build_prompt(g, seat, tpl)[0], head)
                for w in re.findall(r"(?i)grenade|ammo|fuse|\\blimited", t): bad.append((seed, r, seat, w))
                if "PREVIOUS ROUND" in t or "LAST 2 ROUNDS" in t: hist += 1
            acts = []
            for seat in (0, 1):
                a, _f = Q.choose("naive", g.s, seat, 12, random.Random(seed * 7 + seat)); shots += 1; gren += a.get("weapon") == "grenade"
                acts.append(parse.parse_reply(PS.view(g.s, seat), "\\boxed{%s}" % parse.to_compact(a), "stop", "compact"))
            g.step(acts); r += 1
    v = PS.view(PS.Game(3000, cap=15).s, 0)
    gb = parse.parse_reply(v, "\\boxed{grenade angle=45 power=60 fuse=3}", "stop", "compact"); gn = parse.parse_reply(v, "\\boxed{grenade angle=45 power=60}", "stop", "compact"); bz = parse.parse_reply(v, "\\boxed{bazooka angle=45 power=60}", "stop", "compact")
    print("grenade box ->", gb["invalid"], "|", gn["invalid"], "| bazooka box invalid:", bz["invalid"])
ok = not bad and gren == 0 and gb["invalid"] and gn["invalid"] and not bz["invalid"] and PS.ALLOWED == ("bazooka", "grenade")
print(f"{N} games, {shots} bot shots, grenade shots {gren}, banned words in sent prompts {len(bad)} {bad[:3]}, prompts with history block {hist}, state restored {PS.ALLOWED == ('bazooka', 'grenade')}")
print("CHECK", "GREEN" if ok else "RED"); sys.exit(0 if ok else 1)
