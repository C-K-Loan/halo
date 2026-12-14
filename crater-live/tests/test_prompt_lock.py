#!/usr/bin/env python3
"""Prompt-lock tests. CPU only; no API, no Modal, no GPU. `python3 tests/test_prompt_lock.py [--dry-integration]`
Renders the SAME 8+ engine game states through all four prompt paths and asserts byte identity with crater_p2.lockprompt:
  (a) teacher data generator   tools/p2b_teacher_data.py   P2.build_prompt(g, s, C.template())[0]            (before adapter: expected to DIFFER; after crater_p2.lock_adapters: identical)
  (b) SFT row builder          user content of sft_p2b.jsonl rows (= (a) prompt text) + wrapper sft_text / sft_row
  (c) eval harness             tools/game_score/game_score.py Pr.build_prompt via tools/game_score_p3p4.py install(lock) + P2.install_prompt   (as-is) and via adapter
  (d) env                      crater_p2.core.P2SeatEpisode.prompt / own_prompt (halo_env._reset_single) 
plus guard negative tests and the wrapper. Stand-in lock = crater_p2/PROMPT_LOCK.candidate.txt (+ .sha256)."""
import contextlib, copy, os, re, shutil, sys, tempfile, random
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tools", "game_score")]
from crater15 import par_sim as PS, prompt as Pr15, parse, policies as Q, base_wrapper as BW
from crater_p1 import core as C
from crater_p2 import lockprompt as L, lockguard as G, lock_adapters as AD, core as K, prompt as Pr2
from crater_p2.bazooka_only import bazooka_only

LOCK = L.CANDIDATE_LOCK
FAILS = []
def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info)
    if not cond: FAILS.append(name)

def raises_exit(fn):
    try: fn()
    except SystemExit as e: return str(e)
    return None

# ---- states ------------------------------------------------------------------------------------------------------------------------
def collect():
    """-> [(label, game snapshot, seat)]: round 1 (2 maps x 2 seats), mid game, after a skipped round (walk 0), late game; all with history lines where the game is past round 1."""
    out = []
    with bazooka_only(), PS.rules():
        for seed, skip_round in ((3000, 3), (3005, 2)):
            g = PS.Game(seed, cap=15); r = 0
            while g.end is None and r < 9:
                if r in (0, 1, skip_round + 1, 5, 8):
                    for seat in (0, 1): out.append((f"seed{seed}-r{r + 1}-seat{'AB'[seat]}" + ("-after-skip" if r == skip_round + 1 else ""), copy.deepcopy(g), seat))
                acts = []
                for seat in (0, 1):
                    if r == skip_round and seat == 0: acts.append({"action": dict(K.SKIP_ACTION), "invalid": None}); continue     # walk 0, no shot
                    a, _f = Q.choose("naive", g.s, seat, 12, random.Random(seed * 7 + seat + r))
                    acts.append(parse.parse_reply(PS.view(g.s, seat), "\\boxed{%s}" % parse.to_compact(a), "stop", "compact"))
                g.step(acts); r += 1
    return out

# ---- the four paths ----------------------------------------------------------------------------------------------------------------
def path_a(g, seat):                       # tools/p2b_teacher_data.play_game: `P2.build_prompt(g, s, C.template())[0]` with P2 = crater_p2.prompt
    import p2b_teacher_data as td
    return td.P2.build_prompt(g, seat, C.template())[0]

def path_b(g, seat):                       # tools/p2b_teacher_data.finish_summary: rows[...]["messages"][0]["content"] = c["prompt"] = path (a) text
    row = {"messages": [{"role": "user", "content": path_a(g, seat)}, {"role": "assistant", "content": "x \\boxed{bazooka angle=45 power=50}"}], "meta": {}}
    return row["messages"][0]["content"]

def path_c_asis(g, seat, lock=LOCK):       # eval: game_score_p3p4 install(file) + P2.install_prompt(head) -> crater15.prompt.build_prompt, template P1 (GS.TEMPLATE)
    import game_score_p3p4 as G3, game_score_p2 as P2h
    saved = (P2h.BLOCK_PATH, P2h.load_block, P2h.insert_block, P2h.remove_block, Pr15.build_prompt, dict(P2h._STATE))
    try:
        P2h._STATE["patched"] = False; head, _blk = G3.install(lock); P2h.install_prompt(head)
        return Pr15.build_prompt(g, seat, Pr15.load_template(os.path.join(ROOT, "crater15", "templates", "P1.txt")))[0]
    finally:
        (P2h.BLOCK_PATH, P2h.load_block, P2h.insert_block, P2h.remove_block, Pr15.build_prompt) = saved[:5]; P2h._STATE.clear(); P2h._STATE.update(saved[5])

def path_c_plain(g, seat):                 # eval without any p3p4 splice: the plain crater15 builder (what game_score.play_game calls)
    return Pr15.build_prompt(g, seat, Pr15.load_template(os.path.join(ROOT, "crater15", "templates", "P1.txt")))[0]

def path_d(g, seat):                       # env: P2SeatEpisode.prompt (halo_env._reset_single -> ep.own_prompt())
    ep = K.P2SeatEpisode(20261215, 0, 0, cap=K.CAP_ROUNDS); ep.game = g          # the env renders through lockprompt + lockguard itself (K.LOCK_PATH; None = PROMPT_LOCK.txt)
    old, K.LOCK_PATH = K.LOCK_PATH, LOCK
    try: return ep.prompt(seat)
    finally: K.LOCK_PATH = old

def first_diff(a, b):
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b))); return f"byte {i}: {a[max(0, i - 20):i + 30]!r} vs {b[max(0, i - 20):i + 30]!r}"

def main(argv):
    states = collect(); check("collected >= 8 states incl. round 1, mid game, skipped round", len(states) >= 8 and any("r1-" in s[0] for s in states) and any("after-skip" in s[0] for s in states), f"{len(states)} states")
    with bazooka_only(), PS.rules():
        ref = [L.render_prompt(g, seat, LOCK) for _, g, seat in states]
        skip_states = [t for (lab, _, _), t in zip(states, ref) if "after-skip" in lab]
        check("history lines present in mid/late states, 'walk 0' line present in after-skip states", all("LAST 2 ROUNDS" in t or "PREVIOUS ROUND" in t for (lab, _, _), t in zip(states, ref) if "r1-" not in lab) and all("walk 0" in t for t in skip_states), f"{len(skip_states)} skip states")
        for (lab, _, _), t in zip(states, ref): G.check_prompt(t, LOCK)
        check("guard accepts every lockprompt render (bare)", True)
        G.check_prompt(L.reply_wrapper(ref[0]), LOCK, wrapped=True); check("guard accepts wrapped render", True)
        check("lockprompt head == lock file head; observation == crater15 builder observation (bazooka_only)", all(t.startswith(L.load_head(LOCK)) and t.split(L.MARK, 1)[1] == path_c_plain(g, s).split(L.MARK, 1)[1] for t, (_, g, s) in zip(ref, states)))
        # --- before adapters: which paths already agree?
        before = {n: [f(g, s) for _, g, s in states] for n, f in (("a_teacher", path_a), ("b_sft_row", path_b), ("c_eval_plain_builder", path_c_plain), ("c_eval_p3p4_splice", path_c_asis), ("d_env", path_d))}
        for n, v in before.items():
            same = sum(x == r for x, r in zip(v, ref)); print(f"BEFORE adapter  {n:22s} identical to lockprompt: {same}/{len(ref)}" + ("" if same == len(ref) else "   first diff " + first_diff(v[[x == r for x, r in zip(v, ref)].index(False)], ref[[x == r for x, r in zip(v, ref)].index(False)])))
        # --- after adapters
        with AD.locked(LOCK):
            after = {n: [f(g, s) for _, g, s in states] for n, f in (("a_teacher", path_a), ("b_sft_row", path_b), ("c_eval_plain_builder", path_c_plain), ("d_env", path_d))}
        for n, v in after.items(): check(f"AFTER adapter {n}: byte-identical on all {len(ref)} states", v == ref)
        check("adapters restored on exit (path a differs from lockprompt again)", path_a(states[0][1], 0) != ref[0] and Pr15.build_prompt is not AD._SAVED)
        check("(c) eval via game_score_p3p4 --prompt-file <lock> (no adapter needed): byte-identical", before["c_eval_p3p4_splice"] == ref)
        # --- wrapper: one function for SFT rows, eval, self-play
        w = [L.reply_wrapper(t) for t in ref]
        check("wrapper = prompt + '\\n\\nReply:\\n' in lockprompt, crater_p1.core.wrapped (eval/self-play), base_wrapper (SFT)", all(a == C.wrapped(t) == BW.build_prompt_text(t) == t + "\n\nReply:\n" for a, t in zip(w, ref)))
        txt, spans = L.sft_text(ref[0], "Think.\n\\boxed{bazooka angle=45 power=50}"); check("SFT sample = wrapped prompt + reply + EOS, loss starts after the wrapper", txt.startswith(w[0]) and txt[spans[0][0]:] == "Think.\n\\boxed{bazooka angle=45 power=50}</s>")
        row = L.sft_row(ref[0], "x \\boxed{bazooka angle=45 power=50}", {"row_id": "t"}, LOCK); check("sft_row has lock sha in meta, user content = bare prompt", row["meta"]["prompt_lock_sha256"] == L.sha256_file(LOCK) and row["messages"][0]["content"] == ref[0])
        check("lock_info provenance fields", set(L.lock_info(LOCK)) == {"prompt_lock_path", "prompt_lock_sha256", "prompt_wrapper"})
    negative_tests(ref)
    if "--dry-integration" in argv: dry_integration()
    print("RESULT", "GREEN" if not FAILS else f"RED {FAILS}"); return 1 if FAILS else 0

# ---- negatives ---------------------------------------------------------------------------------------------------------------------
def negative_tests(ref):
    t = ref[3]; d = tempfile.mkdtemp(prefix="lockneg-")
    def mk(name="PROMPT_LOCK.txt", sha=True, text=None):
        p = os.path.join(d, name); open(p, "wb").write(text if text is not None else open(LOCK, "rb").read())
        for x in (L.sha_path(p),): 
            if os.path.exists(x): os.remove(x)
        if sha: open(L.sha_path(p), "w").write(f"{L.sha256_file(p)}  {name}\n")
        return p
    good = mk(); G.check_prompt(t, good); check("neg: copy of the lock in another dir passes", True)
    m = raises_exit(lambda: G.check_prompt(t.replace("up to 40 damage", "up to 41 damage").replace("Up to 40 damage", "Up to 41 damage"), good)); check("neg: one changed byte in the head refused", m and "head differs" in m, (m or "")[:90])
    m = raises_exit(lambda: G.check_prompt(t.replace("MAP:", "MAP;", 1), good)); check("neg: MAP: -> MAP; refused", m and "head differs" in m)
    m = raises_exit(lambda: G.check_prompt(t.rstrip("\n") + " ", good)); check("neg: trailing space in the observation refused", m is not None)
    nosha = mk("NOSHA.txt", sha=False); m = raises_exit(lambda: G.check_prompt(t, nosha)); check("neg: missing sha file refused", m and "sha file" in m and "missing" in m, (m or "")[:80])
    p = mk("BADSHA.txt"); open(L.sha_path(p), "w").write("0" * 64 + "  x\n"); m = raises_exit(lambda: G.check_prompt(t, p)); check("neg: wrong sha refused", m and "sha256 mismatch" in m)
    p = mk("EDITED.txt"); open(p, "ab").write(b" "); m = raises_exit(lambda: G.check_prompt(t, p)); check("neg: lock edited after sha written refused", m and "sha256 mismatch" in m)
    m = raises_exit(lambda: G.check_prompt(t, os.path.join(d, "NOPE.txt"))); check("neg: missing lock file refused", m and "does not exist" in m)
    for word in ("grenade", "AMMO", "fuse", "of 25", "25 rounds"):
        u = t.replace("Reason step by step", f"{word} Reason step by step", 1); m = raises_exit(lambda: G.check_prompt(u, good)); check(f"neg: '{word}' in the prompt refused", m and "forbidden" in m, (m or "")[:70])
    for word in ("grenade", "fuse", "AMMO"):
        raw = open(LOCK, "rb").read().replace(b"WEAPON\n", f"WEAPON {word}\n".encode(), 1); p = mk(f"W_{word}.txt", text=raw); m = raises_exit(lambda: G.check_prompt(t, p)); check(f"neg: lock file containing '{word}' refused", m and "forbidden" in m)
    raw = open(LOCK, "rb").read().replace(b"You are playing Crater, a two-player artillery game. Players A and B have one worm each. Make valid moves to win.\n", b"You are playing Crater, a two-player artillery game.\nPlayers A and B have one worm each. Make valid moves to win.\n", 1)
    p = mk("TWOLINE.txt", text=raw); m = raises_exit(lambda: G.check_prompt(t, p)); check("neg: two-line intro in the lock refused", m and "ONE-line intro" in m)
    a, b = t.split("\n\nWORMS\n", 1); m = raises_exit(lambda: G.check_prompt(a + "\n\nOBJECTS\nmines: none\n\nWORMS\n" + b, good)); check("neg: sections out of order refused", m is not None)
    m = raises_exit(lambda: G.check_prompt(re.sub(r"\n\nOBJECTS\n.*?\n\nGROUND", "\n\nGROUND", t, flags=re.S), good)); check("neg: missing OBJECTS section refused", m and "OBJECTS" in m)
    m = raises_exit(lambda: G.check_prompt(t.replace("\n\nGROUND HEIGHT", "\n\nAMMO bazooka=unlimited\n\nGROUND HEIGHT", 1), good)); check("neg: AMMO line refused", m and "forbidden" in m)
    m = raises_exit(lambda: G.check_prompt(t + "\n\nReply:\n", good)); check("neg: wrapper inside a bare prompt refused", m is not None)
    m = raises_exit(lambda: G.check_prompt(t + "\n\nReply:\n\n\nReply:\n", good, wrapped=True)); check("neg: doubled wrapper refused", m is not None)
    m = raises_exit(lambda: G.check_prompt(t + "\nReply:\n", good, wrapped=True)); check("neg: wrapper with one newline refused", m is not None)
    m = raises_exit(lambda: G.check_prompt(t, good, wrapped=True)); check("neg: wrapped=True without wrapper refused", m is not None)
    m = raises_exit(lambda: G.check_prompt(t.replace(" of 15.", " of 25.", 1), good)); check("neg: 'ROUND n of 25' refused", m is not None)
    try:
        with bazooka_only(), PS.rules(): L.render_prompt(PS.Game(3000, cap=25), 0, LOCK); check("neg: render_prompt refuses cap 25", False)
    except ValueError: check("neg: render_prompt refuses cap 25", True)
    ex = b"Example: \\boxed{walk=5 bazooka angle=45 power=62}\n"
    raw = open(LOCK, "rb").read(); check("lock has the Example line)", ex in raw)
    p = mk("EX2.txt", text=raw.replace(ex, ex + ex, 1)); m = raises_exit(lambda: G.check_prompt(t, p)); check("neg: two Example lines refused", m and "more than one" in m)
    p = mk("EXBAD.txt", text=raw.replace(ex, b"Example: \\boxed{walk=50 bazooka angle=45 power=62}\n", 1)); m = raises_exit(lambda: G.check_prompt(t, p)); check("neg: invalid Example box refused", m and "invalid move" in m, (m or "")[:80])
    p = mk("EXBRACE.txt", text=raw.replace(ex, b"Example: \\boxed{{walk=5}}\n", 1)); m = raises_exit(lambda: G.check_prompt(t, p)); check("neg: Example with braces inside refused", m and "Example" in m)
    p = mk("EXGREN.txt", text=raw.replace(ex, b"Example: \\boxed{grenade angle=45 power=62 fuse=3}\n", 1)); m = raises_exit(lambda: G.check_prompt(t, p)); check("neg: Example with grenade refused", m is not None)
    shutil.rmtree(d, ignore_errors=True)
    import subprocess; s = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "prompt_lock.py"), "freeze", LOCK, "--dest", LOCK], capture_output=True, text=True)
    check("neg: tools/prompt_lock.py freeze refuses to overwrite", s.returncode != 0 and "REFUSED" in (s.stderr + s.stdout))

# ---- optional: fake-server dry run of the real teacher generator with the adapter, then the guard over every SFT row -----------------
def dry_integration():
    import argparse, json, p2b_teacher_data as td
    out = tempfile.mkdtemp(prefix="lock-dry-")
    with AD.locked(LOCK, check=True):
        rc = td.dry(argparse.Namespace(out_root=out))
    rows = [json.loads(l) for l in open(os.path.join(out, "ds", "sft_p2b.jsonl"))]
    bad = 0
    for r in rows:
        try: G.check_prompt(r["messages"][0]["content"], LOCK)
        except SystemExit: bad += 1
    check("dry integration: teacher generator ran (fake server) and every SFT row prompt passes the guard", rc in (0, None) and rows and bad == 0, f"rc={rc} rows={len(rows)} bad={bad}")
    shutil.rmtree(out, ignore_errors=True)

if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
