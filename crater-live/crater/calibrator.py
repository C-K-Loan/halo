"""H6-calibrator: a human-ish adaptive bot. It knows the flight formula but not the weapon constants
(launch speed per power point `s`, wind acceleration per wind point `w`). It records its own bazooka shots,
reads where they landed from state.log, fits s and w by bisection, then aims with a coarse-to-fine grid
under the fitted constants. Bazooka only, never walks."""
from __future__ import annotations

import math

from .players import Player
from .sim import State, trace, validate

S0, W0 = 0.30, 0.15          # deliberately wrong priors (truth 0.4 and 0.3)
S_RANGE, W_RANGE = (0.05, 1.5), (-0.5, 1.5)
FIT_SHOTS = 8
BLAST = 3                    # keep own worms this many columns from the predicted landing


def predict(heights, gravity, x0, y0, angle, power, wind, s, w):
    """Landing (x, y, outcome) of a bazooka shot under constants (s, w). Uses the exact sim integrator."""
    rad = math.radians(angle)
    v = power * s
    st = State(0, heights, [], gravity=gravity)
    return trace(st, x0, y0, round(v * math.cos(rad), 6), round(v * math.sin(rad), 6), wind * w)


def _bisect(f, lo, hi, steps=20):
    """Root of an increasing f on [lo, hi] (clamped to the ends if there is no sign change)."""
    flo, fhi = f(lo), f(hi)
    if flo >= 0:
        return lo
    if fhi <= 0:
        return hi
    for _ in range(steps):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def fit_constants(shots, s=S0, w=W0, sweeps=3, steps=20):
    """shots: dicts with heights, gravity, x0, y0, angle, power, wind, obs_x (ground landings only).
    Returns (s, w). Both objectives are monotone: range error grows with s, wind-signed x error grows with w."""
    def pred_x(sh, s_, w_):
        return predict(sh["heights"], sh["gravity"], sh["x0"], sh["y0"], sh["angle"], sh["power"],
                       sh["wind"], s_, w_)[0]
    usable_s = [sh for sh in shots if abs(math.cos(math.radians(sh["angle"]))) > 0.1]
    usable_w = [sh for sh in shots if sh["wind"] != 0]
    for _ in range(sweeps):
        if usable_s:
            def fs(s_):
                return sum((1 if math.cos(math.radians(sh["angle"])) > 0 else -1) * (pred_x(sh, s_, w) - sh["obs_x"])
                           for sh in usable_s)
            s = _bisect(fs, *S_RANGE, steps)
        if usable_w:
            def fw(w_):
                return sum((1 if sh["wind"] > 0 else -1) * (pred_x(sh, s, w_) - sh["obs_x"]) for sh in usable_w)
            w = _bisect(fw, *W_RANGE, steps)
    return s, w


class CalibratorBot(Player):
    name = "H6-calibrator"

    def __init__(self):
        self.reset()

    def reset(self):
        self.s, self.w = S0, W0
        self.pending = []      # shots fired, landing not yet read
        self.fits = []         # fit-ready shots (ground landings)
        self.trail = []        # one record per own shot, for the convergence study
        self.last_turn = -1
        self.seed = None

    # ---- memory ------------------------------------------------------
    def _read_landings(self, state: State):
        by_turn = {e["turn"]: e for e in state.log}
        learned = False
        for rec in self.pending:
            ev = by_turn.get(rec["turn"])
            if ev is None or not ev.get("impacts"):
                continue
            x, y, outcome = ev["impacts"][0]
            rec.update(obs_x=x, outcome=outcome)
            px = rec["pred_x"]
            self.trail[rec["n"]].update(obs_x=x, outcome=outcome, predict_error=round(px - x, 2),
                                        aim_error=None if rec["target"] is None else round(x - rec["target"], 2))
            if outcome == "ground":
                self.fits.append(rec)
                learned = True
        self.pending = []
        if learned:
            self.s, self.w = fit_constants(self.fits[-FIT_SHOTS:], self.s, self.w)
        if self.trail and "obs_x" in self.trail[-1] and "est_s_after" not in self.trail[-1]:
            self.trail[-1].update(est_s_after=round(self.s, 4), est_w_after=round(self.w, 4))

    # ---- aiming ------------------------------------------------------
    def _aim(self, state, me, enemy):
        heights, g = state.heights, state.gravity
        x0, y0 = me.x + 0.5, heights[me.x] + 1.5
        wind, s, w = state.wind, self.s, self.w
        own = [o.x for o in state.alive(me.team)]
        tx = enemy.x + 0.5
        cache = {}

        def score(a, p):
            if (a, p) not in cache:
                x, _, out = predict(heights, g, x0, y0, a, p, wind, s, w)
                bad = out in ("out", "timeout") or any(abs(x - ox) < BLAST for ox in own)
                cache[(a, p)] = (9e9 if bad else abs(x - tx), x)
            return cache[(a, p)]
        best = min(((score(a, p)[0], a, p) for a in range(0, 181, 5) for p in range(10, 101, 5)))
        _, a0, p0 = best
        best = min(((score(a, p)[0], a, p) for a in range(max(0, a0 - 5), min(180, a0 + 5) + 1)
                    for p in range(max(1, p0 - 5), min(100, p0 + 5) + 1)))
        return best[1], best[2], score(best[1], best[2])[1]

    def act(self, state: State, observation: str = "") -> dict:
        if state.seed != self.seed or state.turn <= self.last_turn:
            self.reset()
            self.seed = state.seed
        self.last_turn = state.turn
        self._read_landings(state)
        me = state.active()
        enemies = state.alive(1 - state.team)
        if me is None or not enemies:
            return validate(state, {"weapon": "skip"})
        enemy = min(enemies, key=lambda e: abs(e.x - me.x))
        angle, power, pred_x = self._aim(state, me, enemy)
        n = len(self.trail)
        self.trail.append({"n": n, "turn": state.turn, "est_s": round(self.s, 4), "est_w": round(self.w, 4),
                           "angle": angle, "power": power, "wind": state.wind, "target": enemy.x + 0.5})
        # pred_x is under the estimated constants; recorded so predict_error can be read once the shot lands
        self.pending.append({"n": n, "turn": state.turn, "heights": list(state.heights), "gravity": state.gravity,
                             "x0": me.x + 0.5, "y0": state.heights[me.x] + 1.5, "angle": angle, "power": power,
                             "wind": state.wind, "pred_x": pred_x, "target": enemy.x + 0.5})
        return validate(state, {"weapon": "bazooka", "angle": angle, "power": power, "move": 0})
