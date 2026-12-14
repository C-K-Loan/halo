#!/usr/bin/env python3
"""LOCKED-prompt teacher test. NEW FILE; the P2 harness (tools/game_score_p2.py) is imported, not edited. Teacher vs bot:naive:12, same first 30 map ids as P1/P2/P2b/P3/P4, round cap 15 from the engine,
BAZOOKA-ONLY mode (crater_p2.bazooka_only context around the whole run), every prompt rendered ONLY by crater_p2.lockprompt (lock = crater_p2/PROMPT_LOCK.txt) and checked by crater_p2.lockguard
(guard at start of the run + on every rendered prompt). Shot log + replies.jsonl. Hard cap 0.60 USD.
  ids | selftest
  teacher --dry-run [--out D] [--lock F]        FAKE local server, no network/key/spend
  teacher --live --yes-api [--out DIR] [--max-usd 0.60] [--concurrency 8] [--lock F]   (default out results/game_score/teacher-locked-30)"""
import argparse, json, os, re, shutil, sys, tempfile, threading, http.server
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import game_score_p2 as P2
T, GS, CRATER = P2.T, P2.GS, P2.CRATER
sys.path.insert(0, CRATER)
from crater_p2 import lockprompt as L, lockguard as G, lock_adapters as AD
from crater_p2 import parse_tolerant as PT
CAP = 15
OUT = os.path.join(GS.OUT_ROOT, "teacher-locked2-30")

def annotate(out):
    """Post-run, additive: weapon_word_missing + invalid_kind per teacher reply in replies.jsonl, weapon_word_missing on every shot row of shots.jsonl (teacher shots joined by map_seed/seat/round). -> kind counter."""
    import collections
    rp, sp, gp = (os.path.join(out, f) for f in ("replies.jsonl", "shots.jsonl", "games.jsonl")); cnt = collections.Counter(); flag = {}
    if os.path.exists(rp):
        rows = [json.loads(l) for l in open(rp) if l.strip()]
        for r in rows:
            c = PT.classify(r.get("text") or "", r.get("finish") or "stop"); r["weapon_word_missing"] = c["weapon_word_missing"]; r["invalid_kind"] = c["kind"]; r["invalid_reason"] = c["reason"]; cnt[c["kind"]] += 1
            flag[(r.get("map_seed"), r.get("seat"), r.get("round"))] = c["weapon_word_missing"]
        open(rp, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    if os.path.exists(sp) and os.path.exists(gp):
        gm = {g["id"]: g for g in (json.loads(l) for l in open(gp) if l.strip())}; rows = [json.loads(l) for l in open(sp) if l.strip()]
        for r in rows:
            g = gm.get(r.get("game")); r["weapon_word_missing"] = bool(r.get("shooter") == "a" and g and flag.get((g.get("map_seed"), g.get("seat"), (r.get("round") or 0) + 1)))
        open(sp, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    return dict(cnt)


def run_locked(spec, out, concurrency, lock, **kw):
    G.check_lock_file(lock)                                      # guard at the start of the stage
    head = L.load_head(lock); saved = (P2.BLOCK_PATH, P2.load_block, P2.install_prompt)
    P2.BLOCK_PATH = lock; P2.load_block = lambda path=lock: head; P2.install_prompt = lambda block: None        # no P2 block splice: the builder is replaced below
    try:
        with PT.lineage_mode(), AD.locked(lock, check=True, p2=False, p15=True):
            P2.run_games(spec, out, concurrency, extra=("--rounds", str(CAP)), **kw)
    finally: P2.BLOCK_PATH, P2.load_block, P2.install_prompt = saved
    m = os.path.join(out, "P2_meta.json")
    if os.path.exists(m):
        d = json.load(open(m)); kinds = annotate(out); d.update(variant="LOCKED", mode="bazooka_only+weapon_word_tolerance", invalid_kinds=kinds, **L.lock_info(lock)); open(os.path.join(out, "LOCKED_meta.json"), "w").write(json.dumps(d, indent=1)); os.remove(m)

def teacher_run(base_url, out, max_usd, concurrency, lock, key_env=T.KEY_ENV, backoff=5.0):
    ad = P2.teacher_adapter(base_url, out, max_usd, concurrency, key_env, backoff); run_locked("oai", out, concurrency, lock, special={"oai": ad}); return ad

def teacher_dry(a):
    lock = a.lock; head = L.load_head(lock); G.check_lock_file(lock)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), P2.FakeP2); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    os.environ["FAKE_KEY"] = "fake-not-a-secret"; tmp = a.out or tempfile.mkdtemp(prefix="teacher-locked-dry-"); ok = True
    def check(name, c, info=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + name, info)
    _orig_fake = P2.fake_reply
    def _fake(prompt, bad=False):                       # dry run only: some replies without the weapon word and some strict-invalid kinds
        import hashlib; h = int(hashlib.md5(prompt.encode()).hexdigest()[:6], 16); r = _orig_fake(prompt, bad)
        if bad: return r
        if h % 11 == 0: return "\\boxed{bazooka angle=45 power=150}"
        if h % 13 == 0: return "\\boxed{walk=1 walk=2 bazooka angle=45 power=50}"
        if h % 4 == 0: return r.replace("bazooka angle", "angle")
        return r
    P2.fake_reply = _fake
    d1 = os.path.join(tmp, "full"); shutil.rmtree(d1, ignore_errors=True); T.Fake.n = 0; P2.FakeP2.sent.clear(); ids = P2.first_ids()
    ad = teacher_run(url, d1, a.max_usd, 8, lock, "FAKE_KEY", 0.1); rows = GS.load_rows(d1); S = P2.FakeP2.sent
    check("30 games complete, same 30 ids as P1/P2/P2b", len(rows) == P2.N_MAPS and sorted(r["id"] for r in rows) == sorted(ids), f"{len(rows)}/{P2.N_MAPS}")
    bad = 0
    for t in S:
        try: G.check_prompt(t, lock)
        except SystemExit: bad += 1
    check(f"EVERY sent prompt passes lockguard.check_prompt and starts with the lock head ({len(S)} requests)", len(S) > 0 and bad == 0 and all(t.startswith(head) for t in S), f"bad {bad}")
    check("no grenade / AMMO / fuse / 'of 25' in any sent prompt, cap 15 text", all(not re.search(r"(?i)grenade|\bammo\b|\bfuse\b|of 25|25 rounds", t) and re.search(r"ROUND \d+ of 15\.", t) for t in S))
    rr = [r["rounds"] for r in rows]; check("no game past round 15", max(rr) <= CAP, f"max rounds {max(rr)}, end kinds {sorted({r['end_kind'] for r in rows})}")
    for f in ("shots.jsonl", "replies.jsonl", "LOCKED_meta.json"): check(f + " written", os.path.exists(os.path.join(d1, f)) and os.path.getsize(os.path.join(d1, f)) > 0)
    meta = json.load(open(os.path.join(d1, "LOCKED_meta.json"))); check("meta carries lock sha256 + mode (bazooka_only+weapon_word_tolerance)", meta["prompt_lock_sha256"] == L.sha256_file(lock) and meta["mode"] == "bazooka_only+weapon_word_tolerance")
    sh = [json.loads(l) for l in open(os.path.join(d1, "shots.jsonl"))]; check("no grenade shot in the shot log (teacher or bot)", bool(sh) and all(r.get("weapon") == "bazooka" for r in sh if "error" not in r), f"{len(sh)} shots")
    check("engine state restored after the run (bazooka_only + tolerance exited)", __import__("crater15.par_sim", fromlist=["x"]).ALLOWED == ("bazooka", "grenade") and __import__("crater15.parse", fromlist=["x"]).parse_reply.__module__ == "crater15.parse" and P2.install_prompt.__name__ == "install_prompt")
    rp = [json.loads(l) for l in open(os.path.join(d1, "replies.jsonl"))]; sh2 = [json.loads(l) for l in open(os.path.join(d1, "shots.jsonl"))]
    nm = sum(r["weapon_word_missing"] for r in rp); okm = sum(r["invalid_kind"] == "ok_weapon_word_missing" for r in rp)
    check("replies.jsonl has weapon_word_missing + invalid_kind on every reply; no-word replies were played (accepted)", all("weapon_word_missing" in r and "invalid_kind" in r for r in rp) and nm > 0 and okm > 0, f"{nm} no-word replies of {len(rp)}, accepted {okm}")
    check("shots.jsonl has weapon_word_missing on every row, true for some teacher shots, never for bot shots", all("weapon_word_missing" in r for r in sh2 if "error" not in r) and any(r["weapon_word_missing"] for r in sh2) and not any(r["weapon_word_missing"] for r in sh2 if r.get("shooter") == "b"), f"{sum(r.get('weapon_word_missing', False) for r in sh2)} of {len(sh2)} shots")
    km = meta["invalid_kinds"]; check("LOCKED_meta.invalid_kinds counts kinds (range, duplicate_action, no_box present in the dry run)", km.get("range", 0) > 0 and km.get("duplicate_action", 0) > 0 and sum(km.values()) == len(rp), str(km))
    P2.fake_reply = _orig_fake
    check("cost <= cap and logged", 0 < ad.spent() <= a.max_usd and os.path.getsize(os.path.join(d1, "cost.jsonl")) > 0, f"spent {ad.spent():.4f} of cap {a.max_usd} USD, {T.Fake.n} requests")
    check("503 retried / no failed calls", json.load(open(os.path.join(d1, "summary.json")))["failed_calls"] == [])
    d2 = os.path.join(tmp, "cap"); shutil.rmtree(d2, ignore_errors=True); cap = 0.02; ad2 = teacher_run(url, d2, cap, 8, lock, "FAKE_KEY", 0.1)
    check("cap works (STOP touched, spent <= cap, < 30 games)", os.path.exists(os.path.join(d2, "STOP")) and ad2.spent() <= cap and len(GS.load_rows(d2)) < P2.N_MAPS, f"cap {cap}, spent {ad2.spent():.4f}, games {len(GS.load_rows(d2))}")
    print("DRY-RUN LOCKED", "GREEN" if ok else "RED", "dirs:", d1, d2); srv.shutdown(); return 0 if ok else 1

def selftest(a):
    from crater15 import par_sim as PS
    ok = True
    with bazooka_only(), PS.rules():
        p = L.render_prompt(PS.Game(3005, cap=CAP), 0, a.lock); G.check_prompt(p, a.lock)
    for name, c in (("rendered prompt passes the guard", True), ("30 ids", len(P2.first_ids()) == 30), ("lock sha", len(L.lock_info(a.lock)["prompt_lock_sha256"]) == 64)):
        ok &= bool(c); print(("PASS " if c else "FAIL ") + name)
    return 0 if ok else 1

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True); sp.add_parser("ids"); s = sp.add_parser("selftest"); s.add_argument("--lock", default=L.DEFAULT_LOCK)
    t = sp.add_parser("teacher"); t.add_argument("--dry-run", action="store_true"); t.add_argument("--live", action="store_true"); t.add_argument("--yes-api", action="store_true"); t.add_argument("--out", default=None)
    t.add_argument("--max-usd", type=float, default=0.60); t.add_argument("--concurrency", type=int, default=8); t.add_argument("--lock", default=L.DEFAULT_LOCK); a = ap.parse_args()
    if a.cmd == "ids": print("\n".join(P2.first_ids()))
    elif a.cmd == "selftest": sys.exit(selftest(a))
    else:
        if a.dry_run: sys.exit(teacher_dry(a))
        if not (a.live and a.yes_api): raise SystemExit("REFUSED: a live run spends API money: needs --live --yes-api (the author's own go)")
        if a.max_usd > 0.60: raise SystemExit("--max-usd above the 0.60 cap")
        G.check_lock_file(a.lock); T.get_key(); teacher_run(T.BASE_URL, a.out or OUT, a.max_usd, a.concurrency, a.lock)
