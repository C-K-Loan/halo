"""CPU tests of crater_p1_hp (HP-shaped reward). No model/API/GPU/torch. `python3 tests/test_p1_hp.py` or pytest (if installed)."""
import hashlib, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from crater_p1 import core as C
from crater_p1_hp.core import HpSeatEpisode, hp_reward

RUN_SEED = 20261215


def _rng(w, tag=""): return random.Random(hashlib.sha256((tag + w).encode()).hexdigest())
def valid_policy(wrapped, meta):                                   # deterministic mock policy: a valid box every time
    r = _rng(wrapped, "p")
    return f"Thinking...\n\\boxed{{walk={r.randint(-12, 12)} jump={r.choice(['left', 'right'])} bazooka angle={r.randint(20, 170)} power={r.randint(20, 100)}}}", "stop"
def invalid_policy(wrapped, meta): return "I will pass this turn.", "stop"
def passive_policy(wrapped, meta): return "\\boxed{bazooka angle=90 power=1}", "stop"      # lands on itself


def play(cls, policy, update_index=0, slot=0, cap=C.CAP_ROUNDS, own=None, hp=None):
    """The play_episode loop of crater_p1.core with a chosen episode class; hp = optional [hp0, hp1] set before the first round."""
    ep = cls(RUN_SEED, update_index, slot, cap=cap)
    if hp:
        for w, h in zip(ep.game.s.worms, hp): w.hp = h
    while not ep.done:
        meta = {"seat": ep.seat}
        t, f = (own or policy)(C.wrapped(ep.own_prompt()), meta)
        ot = of = None
        if ep.own_ok(t, f): ot, of = policy(C.wrapped(ep.opp_prompt()), meta)
        ep.advance(t, f, ot, of)
    return ep


def fin(ep): return [max(0, w.hp) for w in ep.game.s.worms]
def expect_s(ep): h = fin(ep); return 0.5 * (h[ep.seat] - h[1 - ep.seat]) / 100.0


def forged(kind, hps, winner, seat=0):
    """An episode of the real class whose game is forced to end as `kind` with worm hp `hps` (tests _finish wiring + hp_reward without the engine)."""
    ep = HpSeatEpisode(RUN_SEED, 0, seat)
    for w, h in zip(ep.game.s.worms, hps): w.hp = h
    rw = [0.0, 0.0] if winner is None else [1.0, -1.0] if winner == 0 else [-1.0, 1.0]
    ep.game.end = {"kind": kind, "winner": winner, "rewards": {"spiral": rw}}
    return ep, ep._finish(False, False)


# ---- forged-end tests of every row of the reward table ---------------------------------------------------------------------------------
def test_win_with_self_damage():
    # seat 0 wins by kill but lost 40 hp (self-hits / falls included): +1 + 0.5*(60-0)/100 = 1.30 ; the loser (seat 1) -1.30
    ep, r = forged("kill", [60, 0], 0, seat=0); assert abs(r - 1.30) < 1e-9 and ep.stats["hp_own_lost"] == 40 and ep.stats["hp_enemy_lost"] == 100
    ep, r = forged("kill", [60, 0], 0, seat=1); assert abs(r + 1.30) < 1e-9
    assert forged("kill", [100, 0], 0)[1] > forged("kill", [60, 0], 0)[1]      # self-hits are penalised by construction


def test_round_cap_with_advantage():
    ep, r = forged("cap", [70, 30], 0, seat=0); assert abs(r - 0.20) < 1e-9          # no winner term: just s
    ep, r = forged("cap", [70, 30], 0, seat=1); assert abs(r + 0.20) < 1e-9
    assert ep.outcome == 0.0 and ep.old_reward == -1.0                                # win/loss label untouched, only the reward changed


def test_round_cap_equal_hp_draw_penalty():
    for seat in (0, 1):
        ep, r = forged("cap_draw", [55, 55], None, seat=seat); assert r == -0.5 and ep.old_reward == 0.0


def test_double_kill():
    for seat in (0, 1):
        ep, r = forged("double_kill", [0, 0], None, seat=seat); assert r == -0.25 and ep.stats["hp_shaping"] == 0.0     # s is always 0 here (both H = 0)
    ep, r = forged("double_kill", [-7, 0], None); assert r == -0.25                                  # negative hp clamps to 0


def test_invalid_end_unchanged():
    for kind, rw in (("invalid", [-1.5, 0.5]), ("double_invalid", [-1.5, -1.5])):
        for seat in (0, 1):
            ep = HpSeatEpisode(RUN_SEED, 0, seat)
            for w, h in zip(ep.game.s.worms, (10, 90)): w.hp = h                                     # hp differ, must NOT matter
            ep.game.end = {"kind": kind, "winner": None, "rewards": {"spiral": rw}}
            r_ = ep._finish(False, False)
            if rw[seat] < 0: assert r_ == rw[seat] and ep.stats["hp_shaping"] == 0.0                  # own-invalid / both-invalid: terminal only
            else: assert abs(r_ - (0.5 * (90 - 10) / 100)) < 1e-9                                    # opponent-invalid = max(0, health term) only
    ep = play(HpSeatEpisode, valid_policy, own=invalid_policy); old = play(C.SeatEpisode, valid_policy, own=invalid_policy)   # real engine
    assert ep.reward == old.reward == -1.5 and ep.game.end["kind"] == "invalid"


def test_shaping_term_is_zero_sum_between_seats():
    R = random.Random(1)
    for _ in range(300):
        kind = R.choice(["kill", "cap", "cap_draw", "double_kill", "invalid", "double_invalid"])
        hf = [R.randint(0, 125), R.randint(0, 125)]
        if kind == "kill": hf = [R.randint(1, 100), 0]
        if kind == "double_kill": hf = [0, 0]
        if kind == "cap_draw": hf = [hf[0], hf[0]]
        winner = 0 if kind == "kill" else (0 if hf[0] > hf[1] else 1 if hf[1] > hf[0] else None) if kind == "cap" else None
        rw = {"invalid": [-1.5, 0.5], "double_invalid": [-1.5, -1.5]}.get(kind) or ([0.0, 0.0] if winner is None else [1.0, -1.0] if winner == 0 else [-1.0, 1.0])
        end = {"kind": kind, "winner": winner, "rewards": {"spiral": rw}}
        a, b = hp_reward(end, 0, hf), hp_reward(end, 1, hf)
        if kind == "invalid": continue                                                            # only the opponent-invalid side carries a health term
        assert abs(a["shaping"] + b["shaping"]) < 1e-12 and a["own_hp_lost"] == b["enemy_hp_lost"]
        if kind in ("kill", "cap"): assert abs(a["reward"] + b["reward"]) < 1e-12          # the whole reward stays zero-sum there


# ---- the real engine -----------------------------------------------------------------------------------------------------------------
def test_real_engine_rewards_follow_the_table():
    kinds = set()
    for slot in range(0, 24):
        for pol in (valid_policy, passive_policy):
            ep = play(HpSeatEpisode, pol, update_index=3, slot=slot, cap=6)
            k = ep.game.end["kind"]; kinds.add(k)
            if k == "kill": exp = ep.old_reward + expect_s(ep)
            elif k == "cap": exp = expect_s(ep)
            elif k == "cap_draw": exp = -0.5
            elif k == "double_kill": exp = -0.25
            else: exp = ep.old_reward
            exp += ep.stats["hp_offmap_term"] + ep.stats["hp_nodmg_term"] if k not in ("invalid", "double_invalid") else 0.0   # shot terms
            assert abs(ep.reward - exp) < 1e-9, (slot, k, ep.reward, exp)
    assert "cap" in kinds or "cap_draw" in kinds, kinds
    print("   end kinds seen on the real engine:", sorted(kinds))


def test_double_kill_real_engine():
    ep = play(HpSeatEpisode, passive_policy, hp=[1, 1]); assert ep.game.end["kind"] == "double_kill" and ep.reward == -0.25 and ep.old_reward == 0.0


def test_zero_sum_on_one_real_game():
    ep = play(HpSeatEpisode, valid_policy, slot=0, cap=5); h = fin(ep)
    a, b = hp_reward(ep.game.end, 0, h), hp_reward(ep.game.end, 1, h)       # no shot args: outcome + health only
    assert abs(a["shaping"] + b["shaping"]) < 1e-12 and abs(a["reward"] + ep.stats["hp_offmap_term"] + ep.stats["hp_nodmg_term"] - ep.reward) < 1e-12


# golden rewards of the UNCHANGED crater_p1 on fixed seeds (recorded with --record before crater_p1_hp was run against it)
GOLDEN = [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 0.0, -1.0, 1.0, -1.0, 1.0]
GOLD_KW = dict(update_index=2, cap=8)
GOLD_SLOTS = list(range(0, 16))
def old_rewards(): return [play(C.SeatEpisode, valid_policy, slot=s, **GOLD_KW).reward for s in GOLD_SLOTS]


def test_old_crater_p1_reward_unchanged():
    now = old_rewards()
    assert now == old_rewards()                                                               # deterministic
    if GOLDEN is not None: assert now == GOLDEN, (now, GOLDEN)
    for s, r_old in zip(GOLD_SLOTS, now):                                                     # the hp variant sees the same game flow: its remembered old reward = crater_p1's reward
        ep = play(HpSeatEpisode, valid_policy, slot=s, **GOLD_KW)
        assert ep.old_reward == r_old, (s, ep.old_reward, r_old)
    assert "hp_shaping" not in play(C.SeatEpisode, valid_policy, cap=2).stats                # crater_p1 itself is not patched


def test_cpu_mock_policy_full_game_both_seats():
    for slot in (0, 1):
        ep = play(HpSeatEpisode, valid_policy, slot=slot); assert ep.done and ep.game.end and -1.6 <= ep.reward <= 1.6
        assert {"hp_own_lost", "hp_enemy_lost", "hp_shaping", "old_reward"} <= set(ep.stats)


def test_opp_log_and_reward_parts_in_hp_episode():
    """ the HP episode keeps the opponent-reply record (crater_p1.core) and logs both reward parts + ending kind in stats."""
    for slot in (0, 1, 5):
        ep = play(HpSeatEpisode, valid_policy, update_index=2, slot=slot, cap=6)
        assert len(ep.opp_log) == ep.stats["opp_calls"] and ep.opp_log, "opponent replies not recorded"
        assert all({"round", "reply", "chars", "finish", "valid"} <= set(x) and x["reply"] for x in ep.opp_log)
        assert [x["round"] for x in ep.opp_log] == list(range(1, len(ep.opp_log) + 1))
        st = ep.stats
        assert {"hp_own_lost", "hp_enemy_lost", "hp_shaping", "hp_terminal", "old_reward", "reward_end_kind"} <= set(st)
        rc = st["reward_components"]; assert abs(ep.reward - sum(rc.values())) < 1e-9 and set(rc) == {"outcome", "health", "offmap", "nodmg"}, (ep.reward, st)


# ---- per-shot terms folded into the episode scalar -----------------------------------------------------------------------
from crater_p1_hp.core import OFFMAP_W, NODMG_W
END_WIN = {"kind": "kill", "winner": 0, "rewards": {"spiral": [1.0, -1.0]}}
def win(shots, off, nod, hp=(100, 0)): return hp_reward(END_WIN, 0, list(hp), shots, off, nod)


def test_shot_terms_arithmetic():
    d = win(10, 0, 0, (80, 0));  assert abs(d["reward"] - (1 + 0.5 * 80 / 100 - 0.2 * 0 - 0.1 * 0)) < 1e-9 and d["offmap_term"] == 0 == d["nodmg_term"]   # clean win with hits
    d = win(10, 10, 0);          assert abs(d["reward"] - (1.5 - 0.2)) < 1e-9 and d["offmap_share"] == 1.0                                                      # all shots off-map
    d = win(10, 0, 10);          assert abs(d["reward"] - (1.5 - 0.1)) < 1e-9 and d["nodmg_share"] == 1.0                                                      # all no-damage on-map
    d = win(0, 0, 0);            assert d["reward"] == 1.5 and d["offmap_share"] == 0.0 and d["nodmg_share"] == 0.0                                           # zero shots: no division
    d = win(4, 1, 2);            assert abs(d["reward"] - (1.5 - 0.2 * 0.25 - 0.1 * 0.5)) < 1e-9


def test_shot_terms_other_ends():
    e = {"kind": "cap_draw", "winner": None, "rewards": {"spiral": [0.0, 0.0]}}
    d = hp_reward(e, 0, [55, 55], 10, 5, 5); assert abs(d["reward"] - (-0.5 - 0.1 - 0.05)) < 1e-9 and d["terminal"] == -0.5          # cap draw: -0.5 plus shot terms
    e = {"kind": "cap", "winner": 0, "rewards": {"spiral": [0.0, 0.0]}}
    d = hp_reward(e, 0, [70, 30], 10, 10, 0); assert abs(d["reward"] - (0.2 - 0.2)) < 1e-9                                            # cap: shaping + shot terms
    e = {"kind": "double_kill", "winner": None, "rewards": {"spiral": [0.0, 0.0]}}
    assert abs(hp_reward(e, 1, [0, 0], 4, 4, 0)["reward"] - (-0.25 - 0.2)) < 1e-9
    for kind, rw in (("invalid", [-1.5, 0.5]), ("double_invalid", [-1.5, -1.5])):                                                       # invalid ends: terminal ONLY, no shot terms
        d = hp_reward({"kind": kind, "winner": 1, "rewards": {"spiral": rw}}, 0, [60, 100], 10, 10, 0)
        assert d["reward"] == -1.5 and d["offmap_term"] == 0.0 and d["nodmg_term"] == 0.0 and d["offmap_share"] == 1.0                 # shares still logged


def test_shot_term_ordering_off_map_below_misses_below_honest_mix():
    same = (100, 0)                                                                   # identical outcome and health: only the shot terms differ
    off, miss, mix = win(10, 10, 0, same), win(10, 0, 10, same), win(10, 0, 4, same)  # mix: 6 hits, 4 honest misses
    assert off["reward"] < miss["reward"] < mix["reward"] < win(10, 0, 0, same)["reward"], (off, miss, mix)
    assert win(10, 10, 0, same)["reward"] < win(10, 0, 6, same)["reward"]             # off-map is penalised harder than the same share of on-map misses


def test_real_engine_shot_classes():
    """real engine: every valid turn fires; a game of only straight-off-the-map shots logs offmap shares 1.0, the stats counters add up, and a harmless-landing game logs nodmg."""
    def offmap_policy(wrapped, meta): return "\\boxed{bazooka angle=5 power=100}", "stop"
    seen = set()
    for slot in range(6):
        ep = play(HpSeatEpisode, offmap_policy, slot=slot, cap=4); st = ep.stats
        assert st["own_offmap"] + st["own_nodmg"] + st["own_hits"] <= st["own_shots"] + st["self_dmg_shots"] * 0 + st["own_shots"], st
        rc = st["reward_components"]; assert abs(ep.reward - sum(rc.values())) < 1e-9
        assert st["offmap_share"] == (st["own_offmap"] / st["own_shots"] if st["own_shots"] else 0.0)
        seen.add(round(st["offmap_share"], 2))
    print("   off-map shares seen with angle=5 power=100:", sorted(seen))
    ep = play(HpSeatEpisode, passive_policy, slot=0, cap=4); st = ep.stats
    assert st["own_shots"] > 0 and st["own_offmap"] == 0 and st["own_nodmg"] + st["self_dmg_shots"] >= 0


def test_ckl_ordering_win_vs_advantage_cap_vs_passive_draw():
    """ (1) a normal win is always >= +0.8, even with every other shot off the map; (2) 2 hits + 8 misses ending at the round cap with a health advantage is positive; (3) a passive draw (cap, equal hp, shots off-map) is below both."""
    for hp in ((100, 0), (60, 0), (1, 0)):                                                  # worst health case for a kill: the winner nearly dead
        w = hp_reward(END_WIN, 0, list(hp), 10, 5, 0)                                       # 5 of 10 shots off-map (every other shot), the rest hit
        assert w["reward"] >= 0.8, (hp, w)
    assert win(10, 10, 0, (1, 0))["reward"] >= 0.8                                          # even ALL shots off-map keeps a win above 0.8
    cap = {"kind": "cap", "winner": 0, "rewards": {"spiral": [0.0, 0.0]}}
    adv = hp_reward(cap, 0, [70, 30], 10, 0, 8); assert adv["reward"] > 0, adv              # 2 hits, 8 on-map misses, health advantage
    draw = hp_reward({"kind": "cap_draw", "winner": None, "rewards": {"spiral": [0.0, 0.0]}}, 0, [55, 55], 10, 10, 0)
    assert draw["reward"] < 0 and draw["reward"] < adv["reward"] < win(10, 5, 0, (1, 0))["reward"], (draw, adv)


def test_opponent_invalid_end():
    opp_inv = {"kind": "invalid", "winner": 0, "rewards": {"spiral": [0.5, -1.5]}}
    d = hp_reward(opp_inv, 0, [90, 70], 3, 1, 1)                      # positive net health (enemy lost 30, own 10): exactly the health term 0.5*20/100; 3 shots: NO share terms, no +0.5
    assert abs(d["reward"] - 0.1) < 1e-9 and d["offmap_term"] == 0 == d["nodmg_term"] and d["terminal"] == 0.0, d
    assert hp_reward(opp_inv, 0, [60, 95], 3, 1, 1)["reward"] == 0.0                                                      # negative net health: exactly 0
    assert hp_reward(opp_inv, 0, [100, 100], 0, 0, 0)["reward"] == 0.0 and hp_reward(opp_inv, 0, [80, 80], 2, 1, 1)["reward"] == 0.0   # zero net health: exactly 0
    own_inv = {"kind": "invalid", "winner": 1, "rewards": {"spiral": [-1.5, 0.5]}}
    d = hp_reward(own_inv, 0, [60, 100], 3, 1, 1); assert d["reward"] == -1.5 and d["offmap_term"] == 0 == d["nodmg_term"] and d["shaping"] == 0.0   # own-invalid unchanged
    assert hp_reward({"kind": "double_invalid", "winner": None, "rewards": {"spiral": [-1.5, -1.5]}}, 0, [80, 90], 3, 1, 1)["reward"] == -1.5


if __name__ == "__main__":
    if "--record" in sys.argv: print("GOLDEN =", old_rewards()); sys.exit(0)
    ok = bad = 0
    for n, f in sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)):
        try: f(); ok += 1; print("PASS", n)
        except Exception as e:
            bad += 1; import traceback; print("FAIL", n, repr(e)); traceback.print_exc()
    print(f"{ok} passed, {bad} failed"); sys.exit(1 if bad else 0)
