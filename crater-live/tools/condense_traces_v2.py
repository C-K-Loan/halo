#!/usr/bin/env python3
"""T2c condensation v2 re-run): the model sees the game text + the FINAL MOVE and writes 3 sentences of FACTS + a plain description of the move.
It never sees the original reasoning (so flawed logic is not inherited). Code guards: banned claim wording, wind value/sign, positions recomputed from the rules,
distances, angle/power equal to the box, numbers must come from the game text/move. The box tail is appended byte-identical by code."""
import sys, os, re, json, argparse, threading, collections
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import condense_traces as C
from crater15.parse import boxed_contents

SYSTEM = ("You write the short reasoning that precedes a move in a turn-based artillery game. You get the game text and the player's FINAL MOVE. "
          "Write AT MOST 3 SHORT SENTENCES (about 50 words), first person, plain text, no lists, no line breaks. "
          "Sentence 1: ONLY facts copied from the game text: my x and the enemy x, the distance between us in columns, the wind value with its sign, and the weapon/ammo available. "
          "Sentences 2-3: ONLY describe what the move does, in the order given: walk N columns, jump left/right 8 columns, fire bazooka/grenade at angle A with power P (and fuse F). "
          "Do NOT claim the move compensates for wind, aids, avoids, counters, kills, hits, is safe, is best or reaches anything. Do NOT state where a walk or jump ends, and do NOT state any rule. "
          "Use only numbers from the game text or the move. Do not write the final answer and do not write \\boxed. Output only the sentences.")
BAN = re.compile(r"\b(aid\w*|compensat\w*|avoid\w*|counter\w*|against|help\w*|offset\w*|cancel\w*|kill\w*|hit\w*|lethal|finish\w*|safe\w*|guarantee\w*|ensure\w*|sure|despite|resist\w*|penalt\w*|drown\w*|damag\w*|accura\w*|precis\w*|danger\w*|reach\w*|land\w*|maximi\w*|optimal|best|better|ideal|direct\w*|point-blank|clos\w*|protect\w*|exploit\w*|advantage\w*|because|since|so that|therefore|thus)\b", re.I)


def facts(game):
    g = lambda pat: re.search(pat, game)
    mine = g(r"B1 \(yours\) x=(\d+)") or g(r"A1 \(yours\) x=(\d+)"); en = g(r"[AB]1 \(enemy\) x=(\d+)")
    wind = g(r"Wind: ([+-]?\d+)")
    h = re.search(r"GROUND HEIGHT.*?\n((?:\s*\d+:.*\n){12})", game)
    gr = [int(x) for l in h.group(1).strip().split("\n") for x in l.split(":")[1].split()] if h else []
    return int(mine.group(1)), int(en.group(1)), int(wind.group(1)), gr


def cand_positions(game, box):
    """Positions of my worm after each action under rule variants (cliff stop on/off, other-worm block on/off); superset on purpose."""
    x0, ex, w, gr = facts(game); toks = box.split(); out = {x0}
    for cliff in (True, False):
        for block in (True, False):
            x = x0
            for t in toks:
                if t.startswith("walk="):
                    n = int(t[5:]); s = 1 if n > 0 else -1
                    for _ in range(abs(n)):
                        nx = x + s
                        if not 0 <= nx <= 119 or (block and nx == ex) or (cliff and gr and gr[nx] - gr[x] > 3): break
                        x = nx
                elif t.startswith("jump="):
                    s = 1 if t.endswith("right") else -1
                    for _ in range(8):
                        nx = x + s
                        if not 0 <= nx <= 119 or (block and nx == ex): break
                        x = nx
                out.add(x)
    return out


def guards(p, game, box):
    if BAN.search(p): return "banned wording: " + BAN.search(p).group(0)
    x0, ex, w, gr = facts(game); cand = cand_positions(game, box)
    allowed_x = cand | {ex}
    for m in re.finditer(r"\bx\s*=?\s*(-?\d+)", p):
        if int(m.group(1)) not in allowed_x: return f"position x={m.group(1)} not start/enemy/computed"
    dists = {abs(c - ex) for c in cand} | {8, 12} | {abs(int(t[5:])) for t in box.split() if t.startswith("walk=")}
    for m in re.finditer(r"(\d+)[- ]columns?", p):
        if int(m.group(1)) not in dists: return f"distance {m.group(1)} columns not computed"
    for m in re.finditer(r"wind[^.\d+-]*([+-]?\d+)", p, re.I):
        v = m.group(1)
        if (v[0] in "+-" and int(v) != w) or abs(int(v)) != abs(w): return "wind value/sign mismatch"
    for m in re.finditer(r"wind[^.]*?\b(left|right)", p, re.I):
        if w != 0 and ((m.group(1).lower() == "left") != (w < 0)): return "wind direction mismatch"
    for k in ("angle", "power", "fuse"):
        bv = re.search(k + r"=(\d+)", box)
        for m in re.finditer(k + r"\s*=?\s*(\d+)", p, re.I):
            if not bv or int(m.group(1)) != int(bv.group(1)): return f"{k} mismatch"
    bw = re.search(r"walk=([+-]?\d+)", box)
    for m in re.finditer(r"walk(?:s|ed|ing)?\s+(-?\d+)", p, re.I):
        if not bw or abs(int(m.group(1))) != abs(int(bw.group(1))): return "walk mismatch"
    return None


def process(row, client, a, spend, lock, cache, log):
    prose, tail = C.split_reply(row["messages"][1]["content"]); game = row["messages"][0]["content"]; rid = row["meta"]["row_id"]
    if not tail: return row, "no_box"
    box = boxed_contents(row["messages"][1]["content"])[-1]
    user = f"GAME TEXT (for reference):\n{game}\n\nFINAL MOVE: {box}\n\nWrite at most 3 short sentences as instructed. Output only those sentences."
    last = "none"
    for t in range(C.TRIES):
        key = f"{rid}#{t}"
        if key in cache: rec = cache[key]
        else:
            w = (C.est_tokens(SYSTEM + user, True) * C.PM_IN + C.MAX_TOKENS * C.PM_OUT) / 1e6
            with lock:
                if spend[0] + w > a.max_usd: raise C.HardCap(f"max-usd {a.max_usd} would be exceeded (spent {spend[0]:.4f}); stop")
                spend[0] += w
            rec = client.complete(SYSTEM, user if t == 0 else user + "\n\nYour previous attempt was rejected (" + last + "). Fix exactly that; use only plain facts and a plain description of the move.", C.MAX_TOKENS)
            real = 0 if rec.get("failed") else (rec["tin"] * C.PM_IN + rec["tout"] * C.PM_OUT) / 1e6
            with lock:
                spend[0] += real - w
                with open(log, "a") as f: f.write(json.dumps({"key": key, **rec, "usd": real}) + "\n")
        if rec.get("failed"): last = "call failed"; continue
        if rec.get("finish") == "length": last = "cut off"; continue
        p = rec["text"].strip()
        why = guards(p, game, box)
        ok, why2, full = C.accept(p, row, "", tail, a.max_sent, a.max_chars)
        if not why and ok:
            out = {"messages": [row["messages"][0], {"role": "assistant", "content": full}], "meta": {**row["meta"], "condensed": True, "condense_version": "v2", "chars_orig": len(row["messages"][1]["content"]), "chars_new": len(full)}}
            return out, "ok" if t == 0 else f"ok_retry{t}"
        last = why or why2
    return row, "fail:" + last


def main():
    C.SYSTEM = SYSTEM; C.process = process; C.nums = lambda s: set()   # derived numbers (distances) are validated by guards() instead
    C.DEF_OUT = os.path.join(C.CRATER, "results/crater15_dataset/sft_n1_273_condensed.jsonl")
    C.main()


if __name__ == "__main__": main()
