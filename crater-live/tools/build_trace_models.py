#!/usr/bin/env python3
"""Build results/traces-data-models.json for the trace viewer (results/traces.html): stored replies of the Crater 1.5 models
(T2 SFT step 25 / final, T4_selfplay_f1 self-play at update 1/51/101, T4c_hp attempt 3, teacher sample) in the viewer's record schema + extra fields
(ctx = round prompt observation + result text of that round, reward, advantage). Read-only on stored logs; CPU only; no private/transfer items.
Usage: python3 tools/build_trace_models.py [--pull]   (--pull refreshes the raw files from the Volume via ssh privatehost: small files only)"""
import glob, json, os, re, subprocess, sys, shlex, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "overview_cache", "trace_models_raw"); OUT = os.path.join(ROOT, "research", "kb", "traces-data-models.json")
SNAPS = [("T4f1", "W/stages/T4_selfplay_f1", [1, 51, 101]), ("T4c", "W/stages/T4c_hp_a3", [1, 11, 19])]
EXTRACT = r'''
import sys, json, subprocess, os, pyarrow.parquet as pq
D = "/tmp/trm"; os.makedirs(D, exist_ok=True); env = dict(os.environ); env["PATH"] = os.path.expanduser("~/.local/bin") + ":" + env["PATH"]
def get(src, dst): subprocess.run(["modal", "volume", "get", "--force", "crater", src, dst], check=True, capture_output=True, timeout=600, env=env)
for tag, stage, ns in json.loads(sys.argv[1]):
    for n in ns:
        get("%s/ckpt/completions/completions_%05d/rank00.parquet" % (stage, n), D + "/c.parquet")
        get("%s/ckpt/persample/upd-%06d.jsonl" % (stage, n), "%s/ps_%s_%d.jsonl" % (D, tag, n))
        rows = pq.read_table(D + "/c.parquet").to_pylist()
        json.dump([{"i": i, "completion": r["completion"], "reward": r["environment_reward"], "comp": r.get("reward_components"), "details": r["reward_details"], "adv": r["advantage"]} for i, r in enumerate(rows)], open("%s/raw_%s_%d.json" % (D, tag, n), "w"))
get("W/stages/T2_gate/results/crater15_eval_runs/T2g-light", D + "/t2g"); get("W/stages/T2_curve_s25/results/crater15_eval_runs/T2c25-light", D + "/t2c")
print("ok")
'''
def pull():
    os.makedirs(RAW, exist_ok=True)
    r = subprocess.run("ssh -o BatchMode=yes privatehost python3 - " + shlex.quote(shlex.quote(json.dumps(SNAPS, separators=(",", ":")))), shell=True, input=EXTRACT, capture_output=True, text=True, timeout=1800)
    if "ok" not in r.stdout: raise SystemExit("remote extract failed: " + r.stderr[-500:])
    subprocess.run("scp -q -r privatehost:/tmp/trm/raw_*.json privatehost:/tmp/trm/ps_*.jsonl privatehost:/tmp/trm/t2g privatehost:/tmp/trm/t2c %s/" % RAW, shell=True, check=True)
BOX = re.compile(r"\\boxed\{([^{}]*)\}")
def parse_move(box):
    a = {"weapon": None, "angle": None, "power": None, "target": None}
    if not box: return a
    m = re.search(r"\b(bazooka|grenade)\b", box); a["weapon"] = m.group(1) if m else None
    for k in ("angle", "power"):
        m = re.search(k + r"=(-?\d+)", box); a[k] = int(m.group(1)) if m else None
    return a
def mv_text(box):
    """readable parsed move from a \\boxed body, e.g. 'walk -12 / jump left / bazooka 135/80'"""
    if not box: return None
    out = []; m = re.search(r"walk=([+-]?\d+)", box)
    if m: out.append("walk %+d" % int(m.group(1)))
    m = re.search(r"jump=(left|right)", box)
    if m: out.append("jump " + m.group(1))
    m = re.search(r"\b(bazooka|grenade)\b", box)
    if m:
        a = re.search(r"angle=(-?\d+)", box); pw = re.search(r"power=(-?\d+)", box); fu = re.search(r"fuse=(\d+)", box)
        out.append(m.group(1) + " " + (a.group(1) if a else "?") + "/" + (pw.group(1) if pw else "?") + (" f" + fu.group(1) if fu else ""))
    return " / ".join(out) or None
def dmg_of(text):
    """(dealt, taken, self_est, ambiguous) from a round result text (learner = 'You'); self = damage the learner took in steps where the enemy fired nothing that could hit (left the map / no shot): a lower bound, ambiguous=True when a damaging step also had an enemy shot in play"""
    if not text: return None, None, None, False
    m = re.search(r"Damage in the round: you took (\d+).*?, enemy took (\d+)", text)
    if not m: return None, None, None, False
    taken, dealt = int(m.group(1)), int(m.group(2)); self_ = 0; amb = False
    for st in re.split(r"(?m)^Step \d+:", text)[1:]:
        d = re.search(r"Damage in this step: you took (\d+)", st); t = int(d.group(1)) if d else 0
        if not t: continue
        ef = re.search(r"Enemy \(\w\d\) fired[^.]*?(?:\.|$)", st)
        if ef and "left the map" not in ef.group(0): amb = True
        else: self_ += t
    return dealt, taken, self_, amb
def split_blocks(c):
    parts = re.split(r"(?m)^\[(user|assistant)\] ", c)
    return [(parts[i], parts[i + 1].rstrip("\n")) for i in range(1, len(parts) - 1, 2)]
def obs_of(user):
    i = user.find("Observation:"); o = user[i + 12:].strip() if i >= 0 else user
    o = re.sub(r"GROUND HEIGHT for columns.*?\n\n", "GROUND HEIGHT table omitted here (120 columns)\n\n", o, flags=re.S)
    o = re.sub(r"\n\nYour move for.*$", "", o, flags=re.S)
    return o[:2600]
def prev_round(user):
    m = re.search(r"(ROUND \d+ of \d+ RESULT.*?)\n\nYour move for", user, re.S); return m.group(1).strip() if m else None
def rules_of(user):
    i = user.find("Observation:"); return user[:i].strip() if i > 0 else ""
def words(t): return len(t.split())
def rec(model, rid, src, turn, seed, reply, box, valid, hdr, ctx, tag, upd=None, **kw):
    r = {"id": rid, "model": model, "local": True, "kind": "match", "source": src, "file": "see source", "turn": turn, "prompt": "c15-P1", "position": None, "seed": seed, "format": "free text, \\boxed{}",
         "reasoning": ("[" + hdr + "] " + reply)[:6500], "words": words(reply), "action": parse_move(box), "hit": None, "damage": None, "miss": None, "share": None, "value": None, "best": None, "self_damage": None,
         "valid": valid, "is_first_turn": turn == 0, "cites_previous_shot": False, "order": 0, "tag": tag, "ctx": ctx, "box": box}
    r["mv"] = mv_text(box) if valid else None
    r.update(kw); return r
PS = {}
def load_ps():
    for f in glob.glob(os.path.join(RAW, "ps_*.jsonl")):
        m = re.match(r"ps_(\w+?)_(\d+)\.jsonl", os.path.basename(f))
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            PS[(m.group(1), int(m.group(2)), r.get("episode"), r.get("turn"))] = r
def t4_records(tag, run_label, snaps, per_snap=6, max_turns=6):
    load_ps(); out = []; rules = ""
    for n in snaps:
        p = os.path.join(RAW, "raw_%s_%d.json" % (tag, n))
        if not os.path.exists(p): continue
        rows = json.load(open(p)); info = []
        for r in rows:
            d = (json.loads(r["details"]) if isinstance(r["details"], str) else r["details"]).get("p1", {}); info.append((r, d))
        pick = []; used = set()
        def take(pred, k):
            for r, d in sorted(info, key=lambda x: abs(x[1].get("rounds", 99) - (3 if x[1].get("end_kind") == "invalid" else 6))):
                if len([1 for _ in pick]) >= per_snap or k <= 0: break
                if r["i"] in used or not pred(r, d): continue
                pick.append((r, d)); used.add(r["i"]); k -= 1
        take(lambda r, d: d.get("end_kind") == "invalid", 3); take(lambda r, d: d.get("end_kind") == "kill" and float(r["reward"]) > 0, 2); take(lambda r, d: d.get("end_kind") == "kill" and float(r["reward"]) <= 0, 2); take(lambda r, d: True, per_snap)
        for r, d in pick:
            bl = split_blocks(r["completion"]); seat = (re.search(r"You are team (A|B)", bl[0][1]) or [None, "?"])[1]; rules = rules or rules_of(bl[0][1])
            asst = [(k, t) for k, (ro, t) in enumerate(bl) if ro == "assistant"]; end = d.get("end_kind"); nturn = len(asst)
            for ti, (k, reply) in enumerate(asst[:max_turns]):
                user = bl[k - 1][1]; nxt = bl[k + 1][1] if k + 1 < len(bl) else None
                box = (BOX.findall(reply) or [None])[-1]; last = ti == nturn - 1
                bad = last and end == "invalid" and d.get("invalid_side") == "own"
                res = prev_round(nxt) if nxt else ("MATCH ENDED: %s%s (episode reward %s)" % (end, ", reason: " + str(d.get("own_invalid_reason") or d.get("opp_invalid_reason")) if end == "invalid" else "", r["reward"]))
                hdr = "%s update %d, episode %d, seat %s, round %d%s, reward %s, adv %.3f, %s%s" % (run_label, n, r["i"], seat, ti + 1, "/%d" % nturn if nturn <= max_turns else " of %d" % nturn, r["reward"], float(r["adv"]), "INVALID" if bad else "VALID", "; " + r["comp"] if r.get("comp") else "")
                ctx = "ROUND PROMPT (observation; the static rules text is identical for all rows, see the 'prompt rules' button in the header):\n" + obs_of(user) + "\n\nRESULT OF THIS ROUND:\n" + (res or "n/a") + ("\n\nINVALID MOVE: " + str(d.get("own_invalid_reason")) if bad else "")
                dd, dt, ds, da = dmg_of(res if nxt else None); ps = PS.get((tag, n, r["i"], ti), {})
                out.append(rec(tag, "%s-u%d-e%02d:t%d" % (tag, n, r["i"], ti), "%s completions update %d (episode %d)" % (run_label, n, r["i"]), ti, None, reply, box, not bad, hdr, ctx, "%s-u%d" % (tag, n), upd=n, ep=r["i"], reward=float(r["reward"]), adv=ps.get("advantage", float(r["adv"])), tokens=ps.get("reply_tokens"),
                               why=(str(d.get("own_invalid_reason")) if bad else None), dmg_d=dd, dmg_t=dt, dmg_s=ds, dmg_amb=da))
    return out, rules
def t2_records(tag, label, base, ngames=8, max_rounds=6):
    out = []; files = sorted(glob.glob(os.path.join(RAW, base, "games", "*", "calls.jsonl")))
    # games with a mix of end kinds
    summ = []
    for f in files:
        try: s = json.load(open(os.path.join(os.path.dirname(f), "summary.json")))
        except Exception: continue
        summ.append((s["end"]["kind"], s.get("rounds_played", 99), f, s))
    pick = []
    for kind in ("invalid", "kill", "double_kill", "cap"):
        pick += [x for x in sorted((x for x in summ if x[0] == kind), key=lambda x: x[1])][:3 if kind == "invalid" else 3]
    pick = pick[:ngames]
    rules = ""
    for kind, rp, f, s in pick:
        L = [json.loads(l) for l in open(f)]; raws = [x for x in L if x["kind"] == "raw"]; parsed = [x for x in L if x["kind"] == "parsed"]; rounds = {x["round"]: x for x in L if x["kind"] == "round"}
        for k, (rw, pa) in enumerate(zip(raws, parsed)):
            if k >= max_rounds: break
            req = rw["request"]; prompt = req.get("prompt", "") if isinstance(req, dict) else ""; resp = rw["response"]
            reply = resp["choices"][0]["text"] if isinstance(resp, dict) else str(resp)
            rules = rules or rules_of(prompt)
            rr = rounds.get(pa["round"]); res = rr["text"] if rr else "MATCH ENDED: %s (%s)" % (kind, "last reply" if k == len(raws) - 1 else "")
            hdr = "%s %s, game %s, seat %s, round %s, %s tok, %s%s" % (label, "light eval", s["id"], pa["seat"], pa["round"], pa.get("tokens_out"), "VALID" if pa["valid"] else "INVALID", (": " + str(pa.get("invalid_reason"))) if not pa["valid"] else "")
            ctx = "ROUND PROMPT (observation):\n" + obs_of(prompt) + "\n\nRESULT OF THIS ROUND:\n" + res + ("\n\nINVALID MOVE: " + str(pa.get("invalid_reason")) if not pa["valid"] else "")
            dd, dt, ds, da = dmg_of(rr["text"] if rr else None)
            out.append(rec(tag, "%s-%s:t%d" % (tag, s["id"], k), "%s light eval game %s (40 games, vs naive bot)" % (label, s["id"]), k, s.get("map_seed"), reply, pa.get("box"), bool(pa["valid"]), hdr, ctx, "%s-light" % tag, tokens=pa.get("tokens_out"),
                           why=(str(pa.get("invalid_reason")) if not pa["valid"] else None), dmg_d=dd, dmg_t=dt, dmg_s=ds, dmg_amb=da))
    return out, rules
def teacher_records(n=36):
    out = []; files = sorted(glob.glob(os.path.join(ROOT, "research", "kb", "crater15-data", "c15-llm-ds-T*.json")))[::max(1, 704 // 12)][:12]
    for f in files:
        m = json.load(open(f))
        for ri, r in enumerate(m["rounds"][:3]):
            for t in (0,):
                cs = (r.get("calls") or [[], []])[t] or []; acc = next((c for c in cs if c.get("accepted")), cs[-1] if cs else None)
                if not acc or not acc.get("reply"): continue
                prompt = acc.get("prompt") or ""
                hdr = "teacher (Mistral Small 4, reasoning off) dataset game %s, seat A, round %d, %s tok, %s" % (m.get("game_id"), ri + 1, acc.get("tokens_out"), "VALID" if acc.get("valid") else "INVALID")
                ctx = "ROUND PROMPT (observation):\n" + obs_of(prompt) + "\n\nRESULT OF THIS ROUND:\n" + (r.get("text") or "n/a")[:1800]
                dd, dt, ds, da = dmg_of(r.get("text"))
                out.append(rec("teacher", "teacher-%s:r%d" % (m["id"], ri + 1), "teacher dataset game " + str(m.get("game_id")), ri, m.get("seed"), acc["reply"], acc.get("box"), bool(acc.get("valid")), hdr, ctx, "teacher-dataset", tokens=acc.get("tokens_out"),
                               why=(str(acc.get("reason")) if not acc.get("valid") else None), dmg_d=dd, dmg_t=dt, dmg_s=ds, dmg_amb=da))
    return out[:n]
def main():
    if "--pull" in sys.argv or not os.path.isdir(RAW): pull()
    recs = []; entries = []; rules = ""
    for tag, label, snaps, note in (("T4f1", "T4_selfplay_f1", [1, 51, 101], "SPIRAL-style self-play, first run (old reward), updates 1 / 51 / 101"), ("T4c", "T4c_hp attempt 3", [1, 11, 19], "new self-play (health/shot reward), updates 1 / 11 / 19")):
        rr, ru = t4_records(tag, label, snaps); rules = rules or ru; recs += rr; entries.append({"model": tag, "label": "%s (%s): %d replies" % (label, note, len(rr)), "n": len(rr), "stored": True, "cols": "dealt/taken/self (from the next round result text; the last round of a finished match has none), tokens, reward, advantage (per turn)"})
    for tag, label, base, note in (("T2sft25", "T2 SFT step 25", "t2c/T2c25-light", "light eval, 40 games vs naive bot"), ("T2final", "T2 SFT final (step 207)", "t2g/T2g-light", "gate light eval, 40 games vs naive bot")):
        rr, ru = t2_records(tag, label, base); rules = rules or ru; recs += rr; entries.append({"model": tag, "label": "%s (%s): %d replies" % (label, note, len(rr)), "n": len(rr), "stored": True})
    rr = teacher_records(); recs += rr; entries.append({"model": "teacher", "label": "Teacher Mistral Small 4 (dataset games sample): %d replies" % len(rr), "n": len(rr), "stored": True})
    entries.append({"model": "C15base", "label": "Base Ministral 3 3B (500 replies, already in this viewer)", "n": 500, "stored": True, "alias": "c15-base-ministral3b"})
    for e in entries:
        if e["stored"] and "cols" not in e and e["model"] != "C15base": e["cols"] = "dealt / self (lower bound) / taken from the round result text, tokens (reward and advantage only for T4 runs)"
    p2 = glob.glob(os.path.join(ROOT, "results", "game_score", "p2-gpuhost", "*", "replies.jsonl"))
    entries.append({"model": "p2", "label": "T2 final / BASE / T4 u10-100 vs-bot P2 games (gpuhost, 30 per type): replies NOT STORED (games.jsonl + shots.jsonl only)" + (" - %d replies.jsonl found, not wired yet" % len(p2) if p2 else ""), "n": 0, "stored": False})
    entries.append({"model": "t2-p1", "label": "T2 / A1 / A2 P1 evaluation games: replies not stored (bot.json / transfer files only; transfer items are private and excluded)", "n": 0, "stored": False})
    meta = {"note": "Crater 1.5 model replies sampled from stored logs (MEASURED); ctx = round prompt observation + round result text; rules = static prompt prefix shared by all", "models": [{"model": e["model"], "local": True, "kept": e["n"], "stored": e["n"], "with_reasoning": e["n"]} for e in entries if e["n"] and e["model"] != "C15base"], "entries": entries, "rules": rules, "built": time.strftime("%Y-%m-%d %H:%M")}
    json.dump({"meta": meta, "records": recs}, open(OUT, "w"), separators=(",", ":"))
    print("records", len(recs), "size KB", os.path.getsize(OUT) // 1024, {e["model"]: e["n"] for e in entries})
if __name__ == "__main__": main()
