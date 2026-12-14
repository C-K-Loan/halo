import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from crater.arena import play_match
from crater.calibrator import CalibratorBot, fit_constants, predict
from crater.players import make_bot
from crater.sim import new_match, validate, apply_action

TRUE_S, TRUE_W = 0.4, 0.3


def synthetic(n, seed=0):
    rng = random.Random(seed)
    heights = [20] * 120
    shots = []
    while len(shots) < n:
        x0 = rng.randint(10, 100) + 0.5
        angle, power, wind = rng.randint(20, 160), rng.randint(30, 100), rng.randint(-10, 10)
        x, _, out = predict(heights, 10.0, x0, 21.5, angle, power, wind, TRUE_S, TRUE_W)
        if out == "ground":
            shots.append({"heights": heights, "gravity": 10.0, "x0": x0, "y0": 21.5, "angle": angle,
                          "power": power, "wind": wind, "obs_x": x})
    return shots


def test_bisection_recovers_constants():
    s, w = fit_constants(synthetic(8), 0.30, 0.15)
    assert abs(s - TRUE_S) < 0.01 and abs(w - TRUE_W) < 0.02, (s, w)


def test_bisection_with_few_shots():
    s, w = fit_constants(synthetic(3, seed=4), 0.30, 0.15, sweeps=4)
    assert abs(s - TRUE_S) < 0.03 and abs(w - TRUE_W) < 0.06, (s, w)


def test_valid_actions():
    st = new_match(3)
    bot = CalibratorBot()
    for _ in range(6):
        a = bot.act(st, "")
        assert a == validate(st, a) and a["weapon"] == "bazooka" and "invalid" not in a
        apply_action(st, a)


def test_match_vs_random_finishes():
    r = play_match(make_bot("calibrator"), make_bot("L1"), 2)
    assert r["winner"] in (0, 1, None) and r["invalid"][0] == 0
