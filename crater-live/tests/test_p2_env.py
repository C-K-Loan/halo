"""CPU tests of crater_p2 (P2b prompt, cap 15, skip-on-invalid, simple reward). No model/API/GPU/torch. `python3 tests/test_p2_env.py`."""
import hashlib, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crater_p1 import core as C
from crater_p2 import core as K, prompt as PP
from crater_p2.core import P2SeatEpisode

RUN_SEED = 20261215
GOOD = "\\boxed{bazooka angle=90 power=1}"            # lands on the own worm: valid, near-harmless with big hp
BAD = "I will pass this turn."                         # no box -> invalid
FLY = "\\boxed{bazooka angle=45 power=100}"           # flies off map / far: no crater on the own worm, nobody dies (checked on slots 0-7)
AWAY = "\\boxed{walk=0 bazooka angle=90 power=1}"


def rep(t, f="stop"): return (t, f)
def valid_random(wrapped, meta):
    r = random.Random(hashlib.sha256(wrapped.encode()).hexdigest())
    return f"x\n\\boxed{{walk={r.randint(-12, 12)} jump={r.choice(['left', 'right'])} bazooka angle={r.randint(20, 170)} power={r.randint(20, 100)}}}", "stop"


def new(cap=K.CAP_ROUNDS, hp=None, slot=0, upd=0):
    ep = P2SeatEpisode(RUN_SEED, upd, slot, cap=cap)
    if hp:
        for w, h in zip(ep.game.s.worms, hp): w.hp = h
    return ep


def run(ep, own, opp, max_rounds=100):
    """own / opp: lists of reply texts (the last one repeats) or callables(round)->text. Returns the last advance() result."""
    pick = lambda src, i: src(i) if callable(src) else src[min(i, len(src) - 1)]
    res = None
    for i in range(max_rounds):
        if ep.done: break
        ot = pick(own, i); pt = pick(opp, i)
        res = ep.advance(ot, "stop", pt, "stop")
    return res


def forged(kind, winner, hps, own_inv=0, n=10, seat=0):
    ep = new(seat=None) if False else P2SeatEpisode(RUN_SEED, 0, seat)
    for w, h in zip(ep.game.s.worms, hps): w.hp = h
    rw = [0.0, 0.0] if winner is None else [1.0, -1.0] if winner == 0 else [-1.0, 1.0]
    ep.game.end = {"kind": kind, "winner": winner, "rewards": {"spiral": rw}}
    ep.stats["n_replies"], ep.stats["n_invalid"] = n, own_inv
    return ep, ep._finish_game()


# ---- reward table ----------------------------------------------------------------------------------------------------------------------
def test_win_loss_and_cap_forged():
    assert forged("kill", 0, [50, 0])[1] == 1.0 and forged("kill", 0, [50, 0], seat=1)[1] == -1.0         # no health term
    assert forged("cap", 0, [70, 30])[1] == 1.0 and forged("cap", 0, [70, 30], seat=1)[1] == -1.0         # cap, unequal hp: win/loss as the engine decides
    assert forged("cap_draw", None, [60, 60])[1] == -0.5 and forged("cap_draw", None, [60, 60], seat=1)[1] == -0.5
    assert forged("double_kill", None, [0, 0])[1] == -0.25 and forged("double_kill", None, [0, 0], seat=1)[1] == -0.25
    ep, r = forged("cap", 0, [100, 1]); assert ep.stats["cap_end"] and not ep.stats["cap_equal"] and ep.outcome == 1.0
    ep, r = forged("cap_draw", None, [60, 60]); assert ep.stats["cap_end"] and ep.stats["cap_equal"] and ep.outcome == 0.5


def test_real_engine_win_and_loss():
    ep = new(hp=[100, 1]); run(ep, [GOOD], [GOOD]); assert ep.game.end["kind"] == "kill" and ep.reward == 1.0 and ep.outcome == 1.0, (ep.game.end, ep.reward)
    ep = new(hp=[1, 100]); run(ep, [GOOD], [GOOD]); assert ep.game.end["kind"] == "kill" and ep.reward == -1.0 and ep.outcome == 0.0
    ep = new(hp=[1, 1]); run(ep, [GOOD], [GOOD]); assert ep.game.end["kind"] == "double_kill" and ep.reward == -0.25, (ep.game.end, ep.reward)


def test_real_engine_cap_rows():
    kinds = set()
    for slot in range(0, 8):
        ep = new(cap=3, hp=[10000, 10000], slot=slot); run(ep, [FLY], [FLY]); k = ep.game.end["kind"]; kinds.add(k)
        w = [x.hp for x in ep.game.s.worms]
        exp = {"cap": 1.0 if w[ep.seat] > w[1 - ep.seat] else -1.0, "cap_draw": -0.5}[k]
        assert ep.reward == exp and ep.stats["n_invalid"] == 0 and ep.stats["cap_end"] and ep.stats["cap_equal"] == (k == "cap_draw"), (slot, k, ep.reward, exp)
    assert kinds == {"cap", "cap_draw"}, kinds
    ep = new(cap=3, hp=[10000, 7000]); run(ep, [FLY], [FLY]); assert ep.game.end["kind"] == "cap" and ep.reward == 1.0       # more hp wins at the cap
    ep = new(cap=3, hp=[7000, 10000]); run(ep, [FLY], [FLY]); assert ep.game.end["kind"] == "cap" and ep.reward == -1.0


def test_skipped_round_continues_game():
    ep = new(hp=[10000, 10000]); s0 = ep.seat; x0 = ep.game.s.worms[s0].x; ammo0 = dict(ep.game.s.ammo[s0])
    r = ep.advance(BAD, "stop", GOOD, "stop")
    assert not r["done"] and not ep.done and r["skipped"] and len(ep.game.rounds) == 1 and ep.game.end is None
    rec = ep.game.rounds[0]; assert rec["shots"][s0]["fired"] is False and rec["shots"][1 - s0]["fired"] is True      # the skipped worm did not shoot, the other did
    assert ep.game.s.worms[s0].x == x0 and ep.game.s.ammo[s0] == ammo0 and rec["actions"][s0] == K.SKIP_ACTION
    assert ep.stats["n_invalid"] == 1 and ep.stats["n_replies"] == 1 and ep.stats["own_valid"] == 0
    r = ep.advance(GOOD, "stop", GOOD, "stop"); assert not r["done"] and len(ep.game.rounds) == 2 and ep.own_streak == 0
    assert ep.own_ok(BAD, "stop") is True                                                       # the opponent is asked even after an invalid own reply
    cut = new(hp=[10000, 10000]); assert not cut.advance(GOOD, "length", GOOD, "stop")["own_valid"] and not cut.done           # cut off at the token cap = invalid = skip


def test_penalty_is_half_the_invalid_share():
    own = lambda i: BAD if i in (2, 6) else FLY                              # 2 invalid of 10 replies, never 3 in a row
    ep = new(cap=10, hp=[10000, 10000]); run(ep, own, [FLY])
    assert ep.stats["n_replies"] == 10 and ep.stats["n_invalid"] == 2 and abs(ep.stats["invalid_share"] - 0.2) < 1e-12 and ep.game.end["kind"] in ("cap", "cap_draw")
    rc = ep.stats["reward_components"]; assert abs(rc["invalid_penalty"] + 0.1) < 1e-12 and abs(ep.reward - (rc["outcome"] - 0.1)) < 1e-12 and set(rc) == {"outcome", "invalid_penalty"}
    ep, r = forged("kill", 0, [50, 0], own_inv=2, n=10); assert abs(r - 0.9) < 1e-12 and ep.stats["reward_components"] == {"outcome": 1.0, "invalid_penalty": -0.1}


def test_three_in_a_row_ends_at_minus_1_5():
    ep = new(hp=[10000, 10000]); run(ep, [BAD], [GOOD])
    assert ep.done and ep.reward == -1.5 and ep.stats["three_in_row"] == "own" and ep.stats["end_kind"] == "three_in_row_own" and len(ep.game.rounds) == 2 and ep.outcome == 0.0
    assert ep.stats["reward_components"] == {"outcome": -1.5, "invalid_penalty": 0.0}
    ep = new(hp=[10000, 10000]); seq = [BAD, BAD, GOOD, BAD, BAD, GOOD]                    # a valid reply resets the streak
    r = run(ep, lambda i: seq[i] if i < len(seq) else GOOD, [FLY], max_rounds=6); assert not ep.done and ep.stats["three_in_row"] is None and ep.own_streak == 0


def test_opponent_invalid_skips_and_gives_no_bonus():
    ep = new(hp=[10000, 10000]); s = ep.seat; hp0 = ep.game.s.worms[s].hp
    r = ep.advance(GOOD, "stop", BAD, "stop")
    assert not ep.done and r["opp_invalid"] and not r["opp_valid"] and ep.game.rounds[0]["shots"][1 - s]["fired"] is False and ep.game.rounds[0]["shots"][s]["fired"] is True
    assert ep.stats["n_invalid"] == 0 and ep.stats["opp_n_invalid"] == 1
    ep = new(cap=3, hp=[10000, 10000]); seqo = [BAD, GOOD, GOOD]; run(ep, [GOOD], lambda i: seqo[i])               # opponent skips once; the game ends by cap normally
    assert ep.game.end["kind"] in ("cap", "cap_draw") and ep.reward == ep.stats["reward_components"]["outcome"] and ep.reward in (1.0, -1.0, -0.5)    # never +0.5, no bonus
    # opponent 3 in a row: no outcome, learner keeps only its own invalid penalty
    ep = new(hp=[10000, 10000]); run(ep, [GOOD], [BAD]); assert ep.done and ep.stats["three_in_row"] == "opp" and ep.reward == 0.0 and ep.stats["end_kind"] == "three_in_row_opp" and ep.stats["reward_components"] == {"outcome": 0.0, "invalid_penalty": 0.0}
    ep = new(hp=[10000, 10000]); run(ep, [BAD, GOOD, GOOD], [BAD, BAD, BAD])   # own 1 invalid of 3 replies, opponent 3 in a row (own invalid in round 1 resets later): -0.5/3
    assert ep.done and ep.stats["three_in_row"] == "opp" and abs(ep.reward + 0.5 / 3) < 1e-12, (ep.reward, ep.stats)
    ep = new(hp=[10000, 10000]); run(ep, [BAD], [BAD]); assert ep.stats["three_in_row"] == "own" and ep.reward == -1.5     # both in the same round: the learner's -1.5


def test_round_cap_15_enforced():
    assert K.CAP_ROUNDS == 15
    ep = new(hp=[10000, 10000]); GOOD = FLY; assert ep.cap == 15 and ep.game.cap == 15
    rounds_seen = []
    while not ep.done:
        rounds_seen.append(ep.own_prompt().split("ROUND ")[1].split(" of ")[0] + "/" + ep.own_prompt().split(" of ")[-1].split(".")[0][:2]); ep.advance(FLY, "stop", FLY, "stop")
    assert len(ep.game.rounds) == 15 and ep.stats["rounds"] == 15 and ep.game.end["kind"] in ("cap", "cap_draw") and rounds_seen[-1] == "15/15", rounds_seen[-2:]
    ep = new(hp=[10000, 10000]); run(ep, lambda i: BAD if i < 2 else FLY, [FLY]); assert len(ep.game.rounds) == 15 and ep.stats["n_invalid"] == 2      # skipped rounds count toward the cap (round counter advances)
    ep = new(hp=[10000, 10000]); r = None
    for i in range(15):
        r = ep.advance(BAD if i % 3 != 2 else FLY, "stop", FLY, "stop")
    assert ep.done and len(ep.game.rounds) == 15 and ep.game.end["kind"] in ("cap", "cap_draw")


# ---- prompt --------------------------------------------------------------------------------------------------------------------------
def test_prompt_p2b():
    """ the prompt of the P2 episode = crater_p2/PROMPT_LOCK.txt head (byte for byte) + lockprompt observation; no P2b block / v2 template any more."""
    from crater_p2 import lockprompt as L, lockguard as G
    ep = new(); head = L.load_head()
    for t in (ep.own_prompt(), ep.opp_prompt()):
        assert t.startswith(head) and t.count("Observation:") == 1 and "FLIGHT PHYSICS" in t and t.index("FLIGHT PHYSICS") < t.index("Observation:")
        assert "25 rounds" not in t and "of 25" not in t and "after 15 rounds" in t and "ROUND 1 of 15" in t and "AMMO" not in t and "grenade" not in t.lower()
        assert t.startswith(PP.P2B_INTRO + "\n\nMAP:") and "shot to the left" in t
        G.check_prompt(t)
    assert ep.stats["prompt_lock_sha256"] == L.lock_info()["prompt_lock_sha256"]
    ep.advance(FLY, "stop", FLY, "stop"); t2 = ep.own_prompt(); assert "ROUND 2 of 15" in t2 and t2.startswith(head) and "of 25" not in t2 and "25 rounds" not in t2
    try: P2SeatEpisode(RUN_SEED, 0, 0, cap=25).own_prompt(); assert False, "cap 25 must be refused by the locked renderer"
    except ValueError: pass


def test_lock_guard_blocks_modified_lock_and_env_wiring():
    from crater_p2 import core as PC, lockprompt as L
    import shutil, tempfile
    d = tempfile.mkdtemp(); lp = os.path.join(d, "PROMPT_LOCK.txt"); shutil.copy(L.DEFAULT_LOCK, lp); shutil.copy(L.sha_path(L.DEFAULT_LOCK), L.sha_path(lp))
    open(lp, "a").write("x"); PC.LOCK_PATH = lp
    try: new().own_prompt(); assert False, "modified lock must stop the stage"
    except SystemExit as e: assert "sha256 mismatch" in str(e)
    finally: PC.LOCK_PATH = None
    src = open(os.path.join(ROOT, "crater_p2", "halo_env.py")).read()
    assert "lineage_mode()" in src and "check_lock_file" in src and "prompt_lock_sha256" in src
    try: import halo.environments.environment_base                                          # the real env, when halo is importable: lineage mode entered at startup, sha in provenance
    except Exception: return
    from crater_p2 import halo_env as HE
    from crater15 import par_sim as PS
    env = HE.CraterP2Environment.__new__(HE.CraterP2Environment)
    assert PS.ALLOWED != ("bazooka",)
    import contextlib; env._lineage = contextlib.ExitStack()
    from crater_p2 import parse_tolerant as PT, lockguard as G
    G.check_lock_file(L.DEFAULT_LOCK)
    with PT.lineage_mode(): assert PS.ALLOWED == ("bazooka",)
    assert PS.ALLOWED != ("bazooka",)


# ---- original crater_p1 untouched ----------------------------------------------------------------------------------------------------
GOLDEN = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, -1.0, 1.0]     # recorded from untouched crater_p1 (tests/test_p1_hp.py)
def _rng(w, tag=""): return random.Random(hashlib.sha256((tag + w).encode()).hexdigest())
def valid_policy(wrapped, meta):
    r = _rng(wrapped, "p")
    return f"Thinking...\n\\boxed{{walk={r.randint(-12, 12)} jump={r.choice(['left', 'right'])} bazooka angle={r.randint(20, 170)} power={r.randint(20, 100)}}}", "stop"
def old_play(slot):
    ep = C.SeatEpisode(RUN_SEED, 2, slot, cap=8)
    while not ep.done:
        t, f = valid_policy(C.wrapped(ep.own_prompt()), {}); ot = of = None
        if ep.own_ok(t, f): ot, of = valid_policy(C.wrapped(ep.opp_prompt()), {})
        ep.advance(t, f, ot, of)
    return ep.reward


def test_original_crater_p1_byte_identical_and_unpatched():
    from crater15 import prompt as Pr
    P2SeatEpisode(RUN_SEED, 0, 0).own_prompt()                                                 # exercise crater_p2 first
    assert [old_play(s) for s in range(16)] == GOLDEN
    assert "FLIGHT PHYSICS" not in C.SeatEpisode(RUN_SEED, 0, 0).own_prompt() and C.CAP_ROUNDS == 25 and Pr.build_prompt.__module__ == "crater15.prompt"
    sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, "crater_p1", p), "rb").read()).hexdigest()
    assert sha("core.py") == "094266466fe6db9daad1fe5ecd3b9ad9270307297cdc79bfe75643f3552c3c92" and sha("halo_env.py") == "ce0faaaf392afae5b8138280c6f5de8caf299c33669bad4a7c7b29c4a4d1f71e"


# ---- logging -------------------------------------------------------------------------------------------------------------------------
def test_logging_fields_both_seats():
    for slot in (0, 1):
        ep = new(cap=4, hp=[10000, 10000], slot=slot)
        run(ep, lambda i: BAD if i == 1 else FLY, [FLY])
        st = ep.stats; rc = st["reward_components"]
        assert {"n_invalid", "n_replies", "invalid_share", "cap_end", "cap_equal", "three_in_row", "reward_end_kind", "own_shots"} <= set(st) and set(rc) == {"outcome", "invalid_penalty"}
        assert abs(ep.reward - sum(rc.values())) < 1e-12 and ep.seat == slot % 2 and st["n_invalid"] == 1 and st["n_replies"] == 4
        assert len(ep.opp_log) == st["opp_calls"] == 4 and all(x["reply"] for x in ep.opp_log) and [x["round"] for x in ep.opp_log] == [1, 2, 3, 4]


def test_play_episode_driver_runs():
    ep = new(cap=15)
    ev = [valid_random(C.wrapped(ep.own_prompt()), {})]
    while not ep.done:
        t, f = valid_random(C.wrapped(ep.own_prompt()), {}); ot, of = valid_random(C.wrapped(ep.opp_prompt()), {}); ep.advance(t, f, ot, of)
    assert ep.done and ep.reward is not None


if __name__ == "__main__":
    ok = bad = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try: f(); ok += 1; print("PASS", n)
        except Exception as e:
            bad += 1; import traceback; print("FAIL", n, repr(e)); traceback.print_exc()
    print(f"{ok} passed, {bad} failed"); sys.exit(1 if bad else 0)
