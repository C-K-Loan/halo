"""Map generation for the Space: the T1..T8 map kinds, seeded, with the same start-validity rule as the training/eval pipeline
(trimmed copy of crater15.dataset_maps: make_state, check_start, forced_new_game; no manifests, no private data)."""
import os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "crater_engine")
if ENGINE not in sys.path: sys.path.insert(0, ENGINE)
from crater import sim            # noqa: E402
from crater15 import par_sim as P  # noqa: E402

KIND_IDS = {"T1": "hills", "T2": "valley", "T3": "ridge", "T4": "islands", "T5": "steps", "T6": "canyon", "T7": "cells", "T8": "pillars"}
BASE, BLOCK = 61_000_000, 100_000      # public-play seed range: no training (50M), self-play (70M), fixed-eval (90M) or fresh-eval (60M) map is drawn from it
MIN_DIST, MIN_MINE_DIST, SOLID_R, EDGE = 16, 8, 2, 6
CAP = 25


def kind_of_seed(seed):
    n, k = divmod(seed - BASE, BLOCK)
    if 1 <= n <= len(KIND_IDS) and 0 <= k < BLOCK: return f"T{n}", KIND_IDS[f"T{n}"]
    return None


def make_state(seed, kind, cap=CAP, hp=P.HP):
    with P.rules():
        if kind == "pillars":
            from crater import pillars; s = pillars.gen_state(seed, max_turns=2 * cap)
        else: s = sim.new_match(seed, max_turns=2 * cap, worms_per_team=1, kind=kind)
    s.barrels = []
    for w in s.worms: w.hp = hp
    return s


def _probe(s, wi, centers):
    c = s.copy(); ev = P._ev(); h = c.heights
    with P.rules(): P.blast_waves(c, [(x + 0.5, h[x] + 1.0, "bazooka", 0) for x in centers], ev)
    w = c.worms[wi]
    return w.alive and w.hp > 0 and not ev["drowned"]


def check_start(s):
    bad = []; h = s.heights; xs = [w.x for w in s.worms]
    if len(xs) != 2: return ["two_worms"]
    for x in xs:
        if any(not (0 <= c < sim.W) or h[c] <= 0 for c in range(x - SOLID_R, x + SOLID_R + 1)): bad.append("water"); break
    if any(x < EDGE or x >= sim.W - EDGE for x in xs): bad.append("edge")
    if abs(xs[0] - xs[1]) < MIN_DIST: bad.append("min_dist")
    if any(abs(x - m) < MIN_MINE_DIST for x in xs for m in s.mines): bad.append("mine_near")
    if "water" not in bad and "edge" not in bad:
        for wi, x in enumerate(xs):
            for centers in ([x, x], [x - 2, x - 2], [x + 2, x + 2]):
                if not _probe(s, wi, [min(max(c, 0), sim.W - 1) for c in centers]): bad.append("instant_death"); break
            if "instant_death" in bad: break
    return bad


_orig_new_game = P.new_game


def forced_new_game(seed, cap=P.CAP_ROUNDS, hp=P.HP):
    ks = kind_of_seed(seed)
    return make_state(seed, ks[1], cap, hp) if ks else _orig_new_game(seed, cap, hp)


def install(): P.new_game = forced_new_game


def fresh_seed(kind_id, rng=None):
    """A start-valid seed of kind T1..T8 from the public-play range."""
    rng = rng or random.Random(); n = int(kind_id[1:])
    for _ in range(200):
        seed = BASE + BLOCK * n + rng.randrange(BLOCK)
        if not check_start(make_state(seed, KIND_IDS[kind_id])): return seed
    raise RuntimeError("no valid map found")


def new_game(seed, cap=CAP):
    install(); return P.Game(seed, cap)
