"""'pillars' terrain kind (T8), OPT-IN: never drawn by sim.new_match's default kind choice; used through crater15.dataset_maps.make_state (kind forced from the seed).
Nothing in sim.py changes. 1v1 (Crater 1.5), W = 120: 2..4 tall narrow pillars (width 5..8, flat top, vertical sides, 26..46 above the ground they stand on, capped at 64)
between the two worms, low rolling ground (4..14) elsewhere. Worms never on a pillar; the worm on each side stands outside the pillar group (>= 5 columns from the nearest
pillar edge); mines/crates on open ground only, >= 8 columns from either worm. Walk climbs <= 3 and a jump clears 9, so no worm can cross on foot; a high arc passes over
(trace() has no ceiling), blasts cut through (crater 4: a flat shot opens a 5..8 wide pillar in 1-2 shots).
gen_state(seed) -> sim.State (kind 'pillars', barrels none); layout(seed) -> [(x, width, top)]."""
from __future__ import annotations
import random
from . import sim
from .sim import W

H_MIN, H_MAX = 26, 46
W_MIN, W_MAX = 5, 8
FLOOR = (4, 14)
MINE_GAP = 8


def _ground(rng):
    step = rng.choice((6, 8, 10))
    pts = [rng.randint(*FLOOR) for _ in range(W // step + 2)]
    out = []
    for c in range(W):
        i, r = divmod(c, step)
        out.append(max(FLOOR[0], round((pts[i] * (step - r) + pts[i + 1] * r) / step) + rng.randint(-1, 1)))
    return out


def _build(seed, n=None):
    rng = random.Random(seed * 7919 + 31)
    h = _ground(rng)
    n = n or rng.randint(2, 4)
    for _ in range(1000):
        ws = [rng.randint(W_MIN, W_MAX) for _ in range(n)]
        xs, x = [], rng.randint(16, 30)
        for w in ws:
            xs.append(x); x += w + rng.randint(9, 24)
        if xs[-1] + ws[-1] <= 104:
            break
    else:
        raise RuntimeError("no pillar layout")
    pil = []
    for x, w in zip(xs, ws):
        top = min(max(h[x:x + w]) + rng.randint(H_MIN, H_MAX), 64)
        for c in range(x, x + w): h[c] = top
        pil.append((x, w, top))
    pcols = {c for x, w, _ in pil for c in range(x, x + w)}
    left, right = pil[0][0], pil[-1][0] + pil[-1][1]
    wx = [rng.randint(6, left - 5), rng.randint(right + 4, W - 7)]
    if rng.random() < 0.5: wx.reverse()
    worms = [sim.Worm(f"{'AB'[k]}1", k, wx[k]) for k in range(2)]
    land = [c for c in range(6, W - 6) if c not in pcols and not (pcols & {c - 1, c + 1})]

    def scatter(count, taken, gap):
        got = []
        for _ in range(count * 30):
            if len(got) == count: break
            c = rng.choice(land)
            if all(abs(c - o) >= MINE_GAP for o in wx) and all(abs(c - o) >= gap for o in taken + got): got.append(c)
        return sorted(got)
    mines = scatter(rng.randint(1, 3), [], 2)
    crates = scatter(rng.randint(0, 2), mines, 2)
    ammo = [{k: v["ammo"] for k, v in sim.WEAPONS.items() if v["ammo"] is not None} for _ in range(2)]
    return sim.State(seed, h, worms, 0, [0, 0], ammo, [], sim.MAX_TURNS, sim.GRAV, [], mines, crates, [], "pillars"), pil


def gen_state(seed, max_turns=sim.MAX_TURNS, worms_per_team=1):
    assert worms_per_team == 1, "pillars is a 1v1 kind"
    s, _ = _build(seed); s.max_turns = max_turns
    return s


def layout(seed): return _build(seed)[1]
