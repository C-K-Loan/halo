#!/usr/bin/env python3
"""P3 / P4 teacher tests ('ingredients, not recipe'): the P2/P2b harness (tools/game_score_p2.py, imported, not edited) with the STATIC part of the prompt taken VERBATIM from an aim-prompt file
(results/prompts/aim-prompt-v3-constants.txt = P3, aim-prompt-v4-equations.txt = P4): sent prompt = file text up to 'Observation:' (one-line intro ... ANSWER ... FLIGHT PHYSICS block) + the per-round observation the
P1 builder renders (everything after 'Observation:'). Nothing is added, reworded or removed. Same first 30 map ids as P1/P2/P2b, bot:naive:12, round cap 15 from the ENGINE, shot log + replies.jsonl.
  ids | selftest --prompt-file F
  teacher --prompt-file F --dry-run [--out D]   FAKE local server, no network/key/spend
  teacher --prompt-file F --live --yes-api [--out DIR] [--max-usd 0.60 hard cap] [--concurrency 8]   (default out results/game_score/teacher-p3-30 / teacher-p4-30)"""
import argparse, hashlib, json, os, re, shutil, sys, tempfile, threading, http.server
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import game_score_p2 as P2
T, GS, MARK, CRATER = P2.T, P2.GS, P2.MARK, P2.CRATER
CAP = 15
ANS_END = "is an invalid move. An invalid move ends the match at once and counts as a loss with an extra penalty (worse than a normal loss).\n"
VARIANTS = {"v3": ("P3", "teacher-p3-30"), "v4": ("P4", "teacher-p4-30")}

def variant_of(path):
    m = re.search(r"aim-prompt-(v\d)", os.path.basename(path)); return VARIANTS.get(m.group(1) if m else "", ("P" + re.sub(r"\W", "_", os.path.basename(path)), "teacher-" + re.sub(r"\W", "_", os.path.basename(path)) + "-30"))

def load_static(path):
    """(head, block): head = file text up to (not incl.) 'Observation:'; block = the part of head after the ANSWER section (from 'FLIGHT PHYSICS')."""
    t = open(path).read()
    if t.count(MARK) != 1: raise ValueError(f"{path}: expected exactly one 'Observation:' line, found {t.count(MARK)}")
    head = t[:t.index(MARK)]; i = head.find("\nFLIGHT PHYSICS")
    if i < 0 or "ANSWER" not in head[:i]: raise ValueError(f"{path}: no FLIGHT PHYSICS block after the ANSWER section")
    return head, head[i + 1:]

def splice(builder_text, head):
    """generic splice: file head (intro + rules + ANSWER + block) + 'Observation:' + the builder's per-round observation. Raises unless the builder text has exactly one marker."""
    if builder_text.count(MARK) != 1: raise ValueError(f"expected exactly one 'Observation:' in the builder prompt, found {builder_text.count(MARK)}")
    return head + MARK + builder_text.split(MARK, 1)[1]

# plug into the P2 harness (install_prompt calls P2.insert_block(text, block); the 'block' handed to it is the file's whole static head)
def install(path):
    head, block = load_static(path); P2.BLOCK_PATH = path
    P2.load_block = lambda p=path: head; P2.insert_block = lambda text, blk: splice(text, blk)
    P2.remove_block = lambda text, blk: text   # not used here
    return head, block

def run_p3p4(spec, out, concurrency, variant, **kw):
    P2.run_games(spec, out, concurrency, extra=("--rounds", str(CAP)), **kw)
    m = os.path.join(out, "P2_meta.json")
    if os.path.exists(m):
        d = json.load(open(m)); d["variant"] = variant; d["prompt_file"] = os.path.relpath(P2.BLOCK_PATH, CRATER); d["note"] = "block_sha256 = sha256 of the file text up to 'Observation:'"
        open(os.path.join(out, variant + "_meta.json"), "w").write(json.dumps(d, indent=1)); os.remove(m)

def teacher_run(base_url, out, max_usd, concurrency, variant, key_env=T.KEY_ENV, backoff=5.0):
    ad = P2.teacher_adapter(base_url, out, max_usd, concurrency, key_env, backoff); run_p3p4("oai", out, concurrency, variant, special={"oai": ad}); return ad

def teacher_dry(a):
    variant, _ = variant_of(a.prompt_file); head, block = install(a.prompt_file)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), P2.FakeP2); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    os.environ["FAKE_KEY"] = "fake-not-a-secret"; tmp = a.out or tempfile.mkdtemp(prefix=f"teacher-{variant}-dry-"); ok = True
    def check(name, c, info=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name, info)
    d1 = os.path.join(tmp, "full"); shutil.rmtree(d1, ignore_errors=True); T.Fake.n = 0; P2.FakeP2.sent.clear(); ids = P2.first_ids()
    ad = teacher_run(url, d1, a.max_usd, 8, variant, "FAKE_KEY", 0.1); rows = GS.load_rows(d1); S = P2.FakeP2.sent
    check("30 games complete, same 30 ids as P2/P2b", len(rows) == P2.N_MAPS and sorted(r["id"] for r in rows) == sorted(ids), f"{len(rows)}/{P2.N_MAPS}")
    check(f"{variant}: file text up to 'Observation:' is the VERBATIM start of EVERY sent prompt ({len(S)} requests)", len(S) > 0 and all(t.startswith(head + MARK) for t in S))
    check("block (FLIGHT PHYSICS ... ) verbatim, after ANSWER, right before 'Observation:'", all(block in t and t.index("ANSWER") < t.index("FLIGHT PHYSICS") < t.index(MARK) and t.index(MARK) - t.index("FLIGHT PHYSICS") == len(block) for t in S))
    check("no method steps / solved formula / hill rule / brevity line / box example", all(x not in t for t in S for x in ("HOW TO AIM", "t2 =", "sqrt", "hill", "keep the reply short", "Do not repeat", "for example \\boxed", "Examples:")))
    check("equations present iff P4 (After t seconds)", all(("After t seconds" in t) == (variant == "P4") for t in S))
    check("cap 15 in every prompt: 'ROUND n of 15', WIN 'after 15 rounds', no 25", all(re.search(r"ROUND \d+ of 15\.", t) and "after 15 rounds" in t and not re.search(r"of 25|25 rounds", t) for t in S))
    check("intro = exactly one line, old 2-paragraph intro absent", all(t.startswith("You are playing Crater, a two-player artillery game. Players A and B have one worm each. Make valid moves to win.\n\nMAP:") and "You are playing a two-player" not in t and "Two players, A and B" not in t for t in S))
    check("observation part has exactly the builder's AMMO line (observation untouched)", all(len(re.findall(r"^AMMO bazooka=unlimited grenade=\d", t, re.M)) == 1 for t in S))
    rr = [r["rounds"] for r in rows]; check("no game past round 15", max(rr) <= CAP, f"max rounds {max(rr)}, end kinds {sorted({r['end_kind'] for r in rows})}")
    for f in ("shots.jsonl", "replies.jsonl", variant + "_meta.json"): check(f + " written", os.path.exists(os.path.join(d1, f)) and os.path.getsize(os.path.join(d1, f)) > 0)
    sh = [json.loads(l) for l in open(os.path.join(d1, "shots.jsonl"))]; check("shot log has weapon field", bool(sh) and all("weapon" in r for r in sh))
    check("cost <= cap and logged", 0 < ad.spent() <= a.max_usd and os.path.getsize(os.path.join(d1, "cost.jsonl")) > 0, f"spent {ad.spent():.4f} of cap {a.max_usd} USD, {T.Fake.n} requests")
    check("503 retried / no failed calls", json.load(open(os.path.join(d1, "summary.json")))["failed_calls"] == [])
    d2 = os.path.join(tmp, "cap"); shutil.rmtree(d2, ignore_errors=True); cap = 0.02; ad2 = teacher_run(url, d2, cap, 8, variant, "FAKE_KEY", 0.1)
    check("cap works (STOP touched, spent <= cap, < 30 games)", os.path.exists(os.path.join(d2, "STOP")) and ad2.spent() <= cap and len(GS.load_rows(d2)) < P2.N_MAPS, f"cap {cap}, spent {ad2.spent():.4f}, games {len(GS.load_rows(d2))}")
    print("DRY-RUN", variant, "GREEN" if ok else "RED", "dirs:", d1, d2); srv.shutdown(); return 0 if ok else 1

def selftest(a):
    from crater15 import par_sim as PS
    head, block = install(a.prompt_file); g = PS.Game(3005, cap=CAP); p1 = P2.Pr.build_prompt(g, 0, P2.Pr.load_template(GS.TEMPLATE))[0]; p = splice(p1, head); ok = True
    f = open(a.prompt_file).read(); obs_f = f.split(MARK, 1)[1]; obs_p = p.split(MARK, 1)[1]
    for name, c in (("sent = file head + builder observation", p.startswith(head + MARK)), ("observation structure equals the file's (same line labels)", [l.split(" ")[0] for l in obs_p.splitlines() if l.strip() and not re.match(r"^\s*\d", l)] == [l.split(" ")[0] for l in obs_f.splitlines() if l.strip() and not re.match(r"^\s*\d", l)]),
                    ("30 ids", len(P2.first_ids()) == 30)):
        ok &= bool(c); print(("PASS " if c else "FAIL ") + name)
    return 0 if ok else 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True); sp.add_parser("ids"); s = sp.add_parser("selftest"); s.add_argument("--prompt-file", required=True)
    t = sp.add_parser("teacher"); t.add_argument("--prompt-file", required=True); t.add_argument("--dry-run", action="store_true"); t.add_argument("--live", action="store_true"); t.add_argument("--yes-api", action="store_true"); t.add_argument("--out", default=None)
    t.add_argument("--max-usd", type=float, default=0.60); t.add_argument("--concurrency", type=int, default=8); a = ap.parse_args()
    if a.cmd == "ids": print("\n".join(P2.first_ids()))
    elif a.cmd == "selftest": sys.exit(selftest(a))
    else:
        if a.dry_run: sys.exit(teacher_dry(a))
        if not (a.live and a.yes_api): raise SystemExit("REFUSED: a live run spends API money: needs --live --yes-api (the author's own go)")
        if a.max_usd > 0.60: raise SystemExit("--max-usd above the 0.60 cap")
        variant, d = variant_of(a.prompt_file); install(a.prompt_file); T.get_key(); teacher_run(T.BASE_URL, a.out or os.path.join(GS.OUT_ROOT, d), a.max_usd, a.concurrency, variant)
