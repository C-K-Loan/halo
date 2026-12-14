#!/usr/bin/env python3
"""Render the REAL alternating P1 (round 1 as FIRST mover; a later round as SECOND mover with history) and diff it against the simultaneous P1 of the same map. CPU only, no model call.
  python3 -m crater15.alt_render_p1 [--out results/crater15_alt_P1_rendered_built.md]"""
from __future__ import annotations
import argparse, difflib, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, prompt as Pr, dataset_maps as D, alt_prompt as AP, alt_wording as A, wording as S, alt_dataset_gen as AG, dataset_gen as G
from crater15.alt_config import CFG, ROOT

OUT = os.path.join(ROOT, "results", "crater15_alt_P1_rendered_built.md")


def sentences(t):
    out = []
    for line in t.split("\n"):
        out += [s for s in re.split(r"(?<=[.:)])\s+(?=[A-Z\\])", line) if s.strip()] or [""]
    return out


def sim_p1(seed, seat=0):
    old = P.new_game; P.new_game = D.forced_new_game
    try: g = P.Game(seed)
    finally: P.new_game = old
    return Pr.build_prompt(g, seat, AP.P1)[0]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=OUT); a = ap.parse_args(argv)
    m = AG.load_manifest(); g = m["games"][0]; ps = AG.sample_prompts(g); r1 = ps[0][1]; s1 = sim_p1(g["map_seed"], g["first_mover"])
    rules_a, rules_s = A.RULES_FULL, S.RULES_FULL
    ss, sa = sentences(s1), sentences(r1); sm = difflib.SequenceMatcher(None, ss, sa, autojunk=False)
    changes = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal": changes.append((tag, ss[i1:i2], sa[j1:j2]))
    dchars = {"rules block (RULES_FULL, placeholders filled)": (len(Pr.fill(rules_s, Pr.consts(CFG.cap_rounds))), len(Pr.fill(rules_a, Pr.consts(CFG.cap_rounds)))),
              "answer spec (ANSWER_COMPACT_SPEC)": (len(S.ANSWER_COMPACT_SPEC), len(A.ANSWER_COMPACT_SPEC)), "whole prompt, round 1 (first mover, no history)": (len(s1), len(r1)),
              "whole prompt, later round (alt: 2 turns of history; sim: 2 rounds, from cost.json plateau)": ((G.read_json(os.path.join(D.OUT_DIR, "cost.json")) or {}).get("plateau_chars", 6100) if False else round((G.read_json(os.path.join(D.OUT_DIR, "cost.json")) or {}).get("plateau_chars", 6100)), len(ps[2][1]))}
    L = [f"# Crater 1.5 ALTERNATING-turn P1, rendered by the real builder (built, no model call)\n",
         f"Built by `python3 -m crater15.alt_render_p1` from `crater15/alt_prompt.py` + `crater15/alt_wording.py` + the locked `templates/P1.txt` (read only). Map: {g['id']} ({g['kind']}, seed {g['map_seed']}), first mover {g['first_mover_name']}.\n",
         "The simultaneous P1 (templates/P1.txt + wording.py) is untouched: the left side of every comparison below is rendered from it by prompt.py for the same map.\n",
         "## Size (chars)\n", "| part | simultaneous | alternating | difference |", "|---|---|---|---|"]
    for k, (x, y) in dchars.items(): L.append(f"| {k} | {x} | {y} | {y - x:+d} ({100 * (y - x) / x:+.0f}%) |")
    L += ["", f"## Sentences changed ({len(changes)} edits between the two round-1 prompts; sentence level, `-` simultaneous, `+` alternating)\n"]
    for i, (tag, o, n) in enumerate(changes, 1):
        L.append(f"### {i}. {tag}")
        if o: L.append("```\n" + "\n".join("- " + x for x in o) + "\n```")
        if n: L.append("```\n" + "\n".join("+ " + x for x in n) + "\n```")
    L += ["", "## Line diff of the two complete round-1 prompts (unified, simultaneous -> alternating)\n", "```diff"]
    L += [x.rstrip("\n") for x in difflib.unified_diff(s1.split("\n"), r1.split("\n"), "simultaneous P1 (round 1)", "alternating P1 (round 1, first mover)", lineterm="", n=0)]
    L += ["```\n", "## ALTERNATING P1, round 1, as FIRST mover (complete text sent to the model)\n", "```", r1, "```\n"]
    for lab, t in ps[1:]: L += [f"## ALTERNATING P1, {lab} (complete text sent to the model; scripted-bot turns fill the history)\n", "```", t, "```\n"]
    L += ["## For comparison: the SIMULTANEOUS P1, same map, round 1\n", "```", s1, "```\n"]
    G.atomic_write(a.out, "\n".join(L)); print(a.out, f"changes {len(changes)}", {k: v for k, v in dchars.items()})
    return changes, dchars


if __name__ == "__main__": main()
