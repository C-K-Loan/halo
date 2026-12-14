"""CPU tests of crater_p1_min (original reward + equal-hp cap -0.5 + off-map share term). No model/API/GPU/torch. `python3 tests/test_p1_min.py` or pytest (if installed)."""
import hashlib, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crater_p1 import core as C
from crater_p1_min.core import MinSeatEpisode, min_reward, OFFMAP_W, CAP_EQUAL_PENALTY

RUN_SEED = 20261222


def _rng(w, tag=""): return random.Random(hashlib.sha256((tag + w).encode()).hexdigest())
def valid_policy(wrapped, meta):
    r = _rng(wrapped, "p")
    return f"Thinking...\n\\boxed{{walk={r.randint(-12, 12)} jump={r.choice(['left', 'right'])} bazooka angle={r.randint(20, 170)} power={r.randint(20, 100)}}}", "stop"
def invalid_policy(wrapped, meta): return "I will pass this turn.", "stop"
def passive_policy(wrapped, meta): return "\\boxed{bazooka angle=90 power=1}", "stop"
def offmap_policy(wrapped, meta): return "\\boxed{bazooka angle=5 power=100}", "stop"


def play(cls, policy, update_index=0, slot=0, cap=C.CAP_ROUNDS, own=None, hp=None, seed=RUN_SEED):
    ep = cls(seed, update_index, slot, cap=cap)
    if hp:
        for w, h in zip(ep.game.s.worms, hp): w.hp = h
    while not ep.done:
        meta = {"seat": ep.seat}
        t, f = (own or policy)(C.wrapped(ep.own_prompt()), meta)
        ot = of = None
        if ep.own_ok(t, f): ot, of = policy(C.wrapped(ep.opp_prompt()), meta)
        ep.advance(t, f, ot, of)
    return ep


def forged(kind, hps, winner, seat=0, shots=0, off=0):
    ep = MinSeatEpisode(RUN_SEED, 0, seat)
    for w, h in zip(ep.game.s.worms, hps): w.hp = h
    rw = [0.0, 0.0] if winner is None else [1.0, -1.0] if winner == 0 else [-1.0, 1.0]
    ep.game.end = {"kind": kind, "winner": winner, "rewards": {"spiral": rw}}
    ep.stats.update(own_shots=shots, own_offmap=off)
    return ep, ep._finish(False, False)


def test_win_loss_unchanged():
    for seat, exp in ((0, 1.0), (1, -1.0)):
        ep, r = forged("kill", [60, 0], 0, seat=seat); assert r == exp and ep.old_reward == exp and ep.stats["reward_components"] == {"outcome": exp, "offmap": 0.0}


def test_double_kill_zero():
    for seat in (0, 1):
        ep, r = forged("double_kill", [0, 0], None, seat=seat); assert r == 0.0 and ep.stats["cap_equal_flag"] == 0.0
    assert play(MinSeatEpisode, passive_policy, hp=[1, 1]).reward == 0.0           # real engine: both die the same round


def test_cap_equal_minus_half():
    for seat in (0, 1):
        ep, r = forged("cap_draw", [55, 55], None, seat=seat); assert r == -0.5 and ep.old_reward == 0.0 and ep.stats["cap_equal_flag"] == 1.0 and ep.stats["reward_components"]["outcome"] == -0.5


def test_cap_unequal_unchanged():
    ep, r = forged("cap", [70, 30], 0, seat=0); assert r == 1.0 and ep.old_reward == 1.0 and ep.stats["cap_equal_flag"] == 0.0
    ep, r = forged("cap", [70, 30], 0, seat=1); assert r == -1.0


def test_invalid_ends_unchanged_no_offmap_term():
    for kind, rw in (("invalid", [-1.5, 0.5]), ("double_invalid", [-1.5, -1.5])):
        for seat in (0, 1):
            ep = MinSeatEpisode(RUN_SEED, 0, seat); ep.stats.update(own_shots=4, own_offmap=4)
            ep.game.end = {"kind": kind, "winner": None, "rewards": {"spiral": rw}}
            r = ep._finish(False, False); assert r == rw[seat] == ep.old_reward and ep.stats["min_offmap_term"] == 0.0 and ep.stats["offmap_share"] == 1.0   # share logged, term 0
    ep = play(MinSeatEpisode, valid_policy, own=invalid_policy); assert ep.reward == -1.5 and ep.game.end["kind"] == "invalid"              # real engine own-invalid
    ep = play(MinSeatEpisode, offmap_policy, own=valid_policy, slot=0)                                                                       # (sanity: a normal game still plays)
    assert ep.done


def test_offmap_share_term():
    assert abs(min_reward({"kind": "kill", "winner": 0, "rewards": {"spiral": [1.0, -1.0]}}, 0, 10, 10)["reward"] - 0.8) < 1e-12           # all off-map: -0.2
    assert min_reward({"kind": "kill", "winner": 0, "rewards": {"spiral": [1.0, -1.0]}}, 0, 10, 0)["reward"] == 1.0                          # none: 0
    assert min_reward({"kind": "kill", "winner": 0, "rewards": {"spiral": [1.0, -1.0]}}, 0, 0, 0)["reward"] == 1.0                           # zero shots: no term
    assert abs(min_reward({"kind": "kill", "winner": 1, "rewards": {"spiral": [-1.0, 1.0]}}, 0, 4, 1)["reward"] - (-1.0 - 0.2 * 0.25)) < 1e-12   # loss also carries it
    assert abs(min_reward({"kind": "cap_draw", "winner": None, "rewards": {"spiral": [0.0, 0.0]}}, 0, 10, 5)["reward"] - (-0.5 - 0.1)) < 1e-12
    assert abs(min_reward({"kind": "double_kill", "winner": None, "rewards": {"spiral": [0.0, 0.0]}}, 1, 4, 4)["reward"] + 0.2) < 1e-12
    ep, r = forged("cap", [70, 30], 0, seat=0, shots=5, off=5); assert abs(r - 0.8) < 1e-12 and abs(ep.stats["reward_components"]["offmap"] + 0.2) < 1e-12 and ep.stats["own_offmap"] == 5


GOLDEN = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, -1.0, 1.0]     # same golden as tests/test_p1_hp.py (crater_p1 untouched)
GOLD_KW = dict(update_index=2, cap=8, seed=20261215)
GOLD_SLOTS = list(range(0, 16))
def old_rewards(): return [play(C.SeatEpisode, valid_policy, slot=s, **GOLD_KW).reward for s in GOLD_SLOTS]


def test_old_crater_p1_reward_unchanged():
    now = old_rewards(); assert now == GOLDEN, (now, GOLDEN)
    for s, r_old in zip(GOLD_SLOTS, now):
        ep = play(MinSeatEpisode, valid_policy, slot=s, **GOLD_KW); assert ep.old_reward == r_old, (s, ep.old_reward, r_old)
        k = ep.game.end["kind"]
        if k in ("kill", "cap", "double_kill"): assert abs(ep.reward - (r_old + ep.stats["min_offmap_term"])) < 1e-12      # only the off-map term moves it
        elif k == "cap_draw": assert ep.reward == -0.5 + ep.stats["min_offmap_term"]
    assert "min_offmap_term" not in play(C.SeatEpisode, valid_policy, cap=2).stats


def test_real_engine_games():
    kinds = set()
    for slot in range(24):
        for pol in (valid_policy, passive_policy, offmap_policy):
            ep = play(MinSeatEpisode, pol, update_index=3, slot=slot, cap=6); st = ep.stats; k = ep.game.end["kind"]; kinds.add(k); rc = st["reward_components"]
            assert abs(ep.reward - sum(rc.values())) < 1e-9 and set(rc) == {"outcome", "offmap"}
            assert st["offmap_share"] == (st["own_offmap"] / st["own_shots"] if st["own_shots"] else 0.0) and abs(st["min_offmap_term"] + 0.2 * st["offmap_share"]) < 1e-12
            if k in ("invalid", "double_invalid"): assert ep.reward == ep.old_reward and st["min_offmap_term"] == 0
            elif k == "cap_draw": assert rc["outcome"] == -0.5 and st["cap_equal_flag"] == 1.0
            else: assert rc["outcome"] == ep.old_reward and st["cap_equal_flag"] == 0.0
            assert len(ep.opp_log) == st["opp_calls"] and (ep.opp_log or k == "invalid")              # opp reply logging stays on
    ep = play(MinSeatEpisode, offmap_policy, slot=0, cap=4); assert ep.stats["own_shots"] > 0
    print("   end kinds seen on the real engine:", sorted(kinds))
    assert "cap_draw" in kinds or "cap" in kinds, kinds


def test_both_seats_logged_and_opp_log():
    for slot in (0, 1, 5):
        ep = play(MinSeatEpisode, valid_policy, update_index=2, slot=slot, cap=6)
        assert ep.seat == slot % 2 and ep.opp_log and [x["round"] for x in ep.opp_log] == list(range(1, len(ep.opp_log) + 1)) and all(x["reply"] for x in ep.opp_log)


if __name__ == "__main__":
    ok = bad = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try: f(); ok += 1; print("PASS", n)
        except Exception as e:
            bad += 1; import traceback; print("FAIL", n, repr(e)); traceback.print_exc()
    print(f"{ok} passed, {bad} failed"); sys.exit(1 if bad else 0)
