"""Weapon sets (research 24, section 6): (a) the full game (W8 / default) is byte-identical to before, (b) a restricted set rejects other weapons everywhere,
(c) the oracle inside a set never beats the full oracle (and grows along the ladder). CPU only; the oracle calls are limited to a few positions."""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "probe"))
from crater import weaponset as W
from crater.oracle import best_action
from crater.protocol import RULES, observe, rules_for, rules_with_weapons
from crater.shots import _position, enforce, restrict_positions, score
from crater.sim import State

HERE = os.path.dirname(__file__)
SUITE1 = json.load(open(os.path.join(HERE, "..", "report", "suites", "suite1-n200-rules2-s2.json")))
H = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
# recorded with the code BEFORE the weapon-set change (backup copy of the old modules): rules texts and the first 20 suite-1 observations
OLD = {"rules_default": "5800c11fe129234d", "rules_v3": "ab5e421e4287e77b",
       "obs": ["d6581f0d53891686", "c5903326945bd790", "8dc458c6890b0604", "902a9f59f19c49b4", "5208c1ed3de67f92", "0c2f3adb0b8aa40b", "99e6a9c7c60f9c4e", "38eeb3f44e8f61df", "0faebb21565d74e3", "51d9854dba68a9a5", "19c34f29ff3c010a", "f037f35b7b326869", "b47c31bd6cf058f5", "81aead1b4e01f14e", "f13812e4afb7c091", "3e0ca9926e7311a5", "d9d8e44908498dc5", "fba2f79863f9b770", "77f7823c627361ac", "c99b2f62d86a3a63"],
       "obs_nomap0": "722bc68452454023"}
BANNED_NAMES = ("grenade", "cluster", "bouncer", "beetle", "airstrike", "punch", "teleport")


def test_resolve_and_tags():
    assert W.resolve(None) is None and W.resolve("W8") is None and W.resolve("full") is None and W.resolve(list(W.FULL)) is None
    assert W.resolve("W1") == ("bazooka",) and W.resolve("bazooka,grenade,bouncer") == ("bazooka", "grenade", "bouncer")
    assert W.tag(None) == "W8" and W.tag(W.LADDER["W4"]) == "W4"
    assert all(set(W.LADDER[a]) < set(W.LADDER[b]) for a, b in (("W1", "W2"), ("W2", "W3"), ("W3", "W4"), ("W4", "W5")))
    try:
        W.resolve("bazooka,laser"); assert False
    except ValueError:
        pass


def test_a_full_game_text_is_byte_identical():
    assert H(RULES) == OLD["rules_default"] and H(rules_for("short")) == OLD["rules_default"] and H(rules_for("v3")) == OLD["rules_v3"]
    for i, p in enumerate(SUITE1[:20]):
        st = State.from_dict(p["state"])
        assert H(observe(st)) == OLD["obs"][i] == H(observe(st, allowed=None))
    assert H(observe(State.from_dict(SUITE1[0]["state"]), variant="no_map")) == OLD["obs_nomap0"]


def test_a_full_game_oracle_and_generator_are_unchanged():
    for p in SUITE1[:3]:
        st = State.from_dict(p["state"]); b, a = best_action(st)
        assert (b, a) == (p["best"], p["oracle"])                                     # stored values were made by the old code
        assert best_action(st, allowed=W.FULL) == (p["best"], p["oracle"])            # explicit full set = the same search
    for k in (0, 1):
        q = _position((1, k)); stored = next(x for x in SUITE1 if x["id"] == f"s1-{k}")
        assert q == stored and "weapon_set" not in q                                   # generator: same dict, no new key


def test_a_probe_v2_config_sha_and_messages_unchanged():
    import probe_v2 as P
    cfg = P.config(); assert cfg == P.config("W8") == P.config(None) and "weapon_set" not in cfg
    stored = json.load(open(os.path.join(HERE, "..", "results", "probe_v2", "floor-start-r1.json")))["config_sha"]
    assert P.config_sha() == stored
    assert P.config_sha(P.config("W2")) != stored and P.config("W2")["weapon_set"] == ["bazooka", "grenade"]
    pos = dict(SUITE1[0], _noair=True); sysm, usr = P.messages(pos)
    assert sysm == rules_for(cfg["prompt"]["rules"]) and usr == observe(State.from_dict(pos["state"]), variant=cfg["prompt"]["observation"])


def test_b_restricted_text_names_only_the_set():
    for ws in (("bazooka",), W.LADDER["W2"], W.SIMPLE):
        for base in (RULES, rules_for("v3")):
            t = rules_with_weapons(base, ws)
            for n in BANNED_NAMES:
                if n not in ws:
                    assert n not in t.split("Damage falls off")[0].split("WEAPONS")[-1], (ws, n)
        st = State.from_dict(SUITE1[0]["state"]); st2 = st.copy(); W.restrict_ammo(st2, ws)
        line = next(l for l in observe(st2, allowed=ws).split("\n") if l.startswith("AMMO"))
        assert all(n not in line for n in BANNED_NAMES if n not in ws) and "bazooka=unlimited" in line


def test_b_restricted_set_rejects_other_weapons():
    pos = dict(SUITE1[0]); pos["weapon_set"] = ["bazooka"]
    for bad in ({"weapon": "grenade", "angle": 45, "power": 50, "fuse": 3}, {"weapon": "punch", "dir": "left"}, {"weapon": "airstrike", "target": 50}, {"weapon": "teleport", "target": 50}):
        assert enforce(pos, bad)["weapon"] == "skip" and "not in play" in enforce(pos, bad)["invalid"]
        assert score(pos, bad)["valid"] is False
    ok = {"weapon": "bazooka", "angle": 45, "power": 50}
    assert enforce(pos, ok) == ok and score(pos, ok)["valid"] is True and enforce(pos, {"weapon": "skip"}) == {"weapon": "skip"}
    assert enforce(SUITE1[0], {"weapon": "grenade", "angle": 45, "power": 50, "fuse": 3})["weapon"] == "grenade"      # no set: untouched
    from crater.players import make_bot
    for p in SUITE1[:3]:
        st = State.from_dict(p["state"]); W.restrict_ammo(st, ("bazooka",))
        assert make_bot("L3", allowed=("bazooka",)).act(st, "")["weapon"] in ("bazooka", "skip")


def test_b_env_option_is_wired_and_default_off():
    import ast
    src = open(os.path.join(HERE, "..", "crater", "halo_env.py")).read(); tree = ast.parse(src)
    init = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "CraterEnvironment" for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    names = [a.arg for a in init.args.args + init.args.kwonlyargs]; assert "weapon_set" in names
    d = dict(zip([a.arg for a in init.args.args][-len(init.args.defaults):], [ast.literal_eval(x) for x in init.args.defaults])); assert d["weapon_set"] is None
    assert "self._ws is None" in src and "allowed=self._ws" in src and "_ws_resolve(weapon_set)" in src


def test_c_oracle_in_a_set_never_beats_the_full_oracle_and_grows_along_the_ladder():
    pos = SUITE1[:4]
    for p in pos:
        full = p["best"]; prev = 0.0
        for name in ("W1", "W2", "W3", "W4", "W5"):
            ws = W.LADDER[name]; st = State.from_dict(p["state"]); W.restrict_ammo(st, ws)
            v, act = best_action(st, allowed=ws)
            assert v <= full + 1e-9 and v >= prev - 1e-9, (p["id"], name, v, prev, full)
            assert act["weapon"] in ws + ("skip",)
            prev = v


def test_restrict_positions_and_generator_with_a_set():
    keep, dropped = restrict_positions(SUITE1[:4], ("bazooka",), procs=2)
    assert all(q["weapon_set"] == ["bazooka"] and q["best"] <= q["best_full"] and q["oracle"]["weapon"] == "bazooka" for q in keep) and len(keep) + dropped == 4
    assert restrict_positions(SUITE1[:2], None)[0] == SUITE1[:2]
    got = next(q for q in (_position((9000, k, None, False, True, ("bazooka",))) for k in range(8)) if q)
    again = _position((9000, int(got["id"].split("-")[1]), None, False, True, ("bazooka",)))
    assert got == again and got["oracle"]["weapon"] == "bazooka" and got["weapon_set"] == ["bazooka"]
    full = _position((9000, int(got["id"].split("-")[1]), None, False, True))
    assert full is None or State.from_dict(full["state"]).wind == State.from_dict(got["state"]).wind        # same seed, same map and wind


def test_b_history_lines_do_not_name_banned_weapons():
    import re
    pat = re.compile("grenade|cluster|bouncer|beetle|airstrike|punch|teleport")
    assert any(pat.search(observe(State.from_dict(p["state"]))) for p in SUITE1)                       # the full game does show them (24 of 200 positions)
    for p in SUITE1:
        assert not pat.search(observe(State.from_dict(p["state"]), allowed=("bazooka",)))
