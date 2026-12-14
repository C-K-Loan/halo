"""Prompt v3: parser, text, caps, and that 'short' (= v2 = legacy 'default') is byte-unchanged and the entry-point default is v3.
Run: python3 tests/test_prompt_v3.py   (or pytest)"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from crater.protocol import (RULES, OUTPUT_CAPS, VARIANTS, max_output_tokens, observe, parse_action, parse_action_v3,
                             rules_for)
from crater.sim import new_match

GOLD = json.load(open(os.path.join(os.path.dirname(__file__), "golden_v2.json")))
OLD = [v for v in VARIANTS if v not in OUTPUT_CAPS and v != "short"]
ST = new_match(GOLD["observe_seed"])
sha = lambda t: hashlib.sha256(t.encode()).hexdigest()


def test_default_and_old_variants_bytes_unchanged():
    for v in OLD:
        assert sha(rules_for(v)) == GOLD["rules_sha256"][v], v
        assert sha(observe(ST, variant=v)) == GOLD["observe_sha256"][v], v


def test_short_is_the_v2_default_bytes():
    assert sha(rules_for("short")) == GOLD["rules_sha256"]["default"] == sha(rules_for("default")) == sha(RULES)
    assert sha(observe(ST, variant="short")) == GOLD["observe_sha256"]["default"]
    assert max_output_tokens("short") is None and "short" in VARIANTS
    for g in GOLD["replies"]:
        assert parse_action(ST, g["reply"], "short") == g["parsed"]


def test_entry_point_default_is_v3(tmp_path):
    import subprocess
    from crater.protocol import DEFAULT_VARIANT
    assert DEFAULT_VARIANT == "v3"
    root = os.path.join(os.path.dirname(__file__), "..")
    run = lambda *a: subprocess.run([sys.executable, "-m", "crater.gym", "--dir", str(tmp_path), *a], cwd=root,
                                    capture_output=True, text=True, timeout=120)
    r = run("new", "--seed", "5", "--id", "dflt")
    assert r.returncode == 0 and "MAX_OUTPUT_TOKENS 1024" in r.stdout and rules_for("v3") in r.stdout
    assert json.load(open(tmp_path / "dflt.json"))["prompt_version"] == "v3"
    r = run("new", "--seed", "5", "--id", "old", "--variant", "short")
    m = json.load(open(tmp_path / "old.json"))
    assert m["prompt_version"] == "v2" and "variant" not in m and rules_for("short") in r.stdout
    r = subprocess.run([sys.executable, "-m", "crater.shots", "tokens", "--n", "2"], cwd=root, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and json.loads(r.stdout)["variant"] == "v3"


def test_halo_env_pins_short():
    src = open(os.path.join(os.path.dirname(__file__), "..", "crater", "halo_env.py")).read()     # source check: halo is not importable here
    assert 'prompt_variant: str = "short"' in src


def test_v2_golden_replies_parse_identically():
    for g in GOLD["replies"]:
        assert parse_action(ST, g["reply"]) == g["parsed"]                       # the default parser is untouched
        new = parse_action_v3(ST, g["reply"])
        if g["reply"].count('"weapon"') <= 1 and not g["reply"].rstrip().endswith("}") or "note" not in new and \
                g["parsed"].get("invalid") != "unknown weapon None":
            assert new == g["parsed"], g["reply"]                               # v3 gives the same action on v2-style replies


def test_v3_cases():
    a = '{"weapon": "bazooka", "angle": 45, "power": 60}'
    good = parse_action_v3(ST, f"The enemy is far, wind helps.\nSo angle 45.\n{a}")
    assert good["weapon"] == "bazooka" and "invalid" not in good
    assert parse_action_v3(ST, f'{{"weapon": "grenade", "angle": 10, "power": 20, "fuse": 3}}\nactually no\n{a}')["weapon"] == "bazooka"   # two JSONs: the last
    assert parse_action_v3(ST, f"```json\n{a}\n```")["weapon"] == "bazooka" and "note" not in parse_action_v3(ST, f"```json\n{a}\n```")
    after = parse_action_v3(ST, f"{a}\nhope that works")
    assert after["weapon"] == "bazooka" and "note" in after                       # tolerated, logged
    assert "invalid" in parse_action_v3(ST, '{"weapon": "bazooka", "angle": 45,')      # truncated: no repair
    assert "invalid" in parse_action_v3(ST, f"reasoning {a}", finish_reason="length")  # cut by the cap
    assert "invalid" in parse_action_v3(ST, "no json at all")
    withplan = parse_action_v3(ST, '{"plan": "x", "weapon": "bazooka", "angle": 45, "power": 60}')
    assert withplan["weapon"] == "bazooka" and "invalid" not in withplan             # plan optional, ignored
    assert parse_action_v3(ST, f'{{"note": 1}} then {a}')["weapon"] == "bazooka"       # JSON without a weapon is skipped
    assert parse_action(ST, f"x {a}", "v3")["weapon"] == "bazooka"                    # dispatch by variant


def test_v3_text_and_caps():
    assert max_output_tokens("v3") == 1024 and max_output_tokens("v3_512") == 512 and max_output_tokens("default") is None
    v3 = rules_for("v3")
    assert '"plan"' not in v3 and "LAST line" in v3 and "1024" in v3 and "512" in rules_for("v3_512")
    assert "FLIGHT PHYSICS" not in v3 and "FLIGHT PHYSICS" in rules_for("v3+formula")
    assert observe(ST, variant="v3") == observe(ST)


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
