"""The three disjoint seed ranges of Crater 1.5. One constant block, imported by eval_maps.py and seed_guard.py. Layout (same as dataset_maps): seed = BASE + 100000*n + k, n = map type 1..8, k = draw counter.
  TRAIN_TEACHER  base 50,000,000  -> 50,100,000..50,899,999  teacher generation maps (results/crater15_dataset/manifest.json, 30 per type; the alternating dataset uses the same seeds)
  EVAL           base 90,000,000  -> 90,100,000..90,899,999  the fixed evaluation set (results/crater15_eval/manifest.json); NEVER seen in training
  SELFPLAY       base 70,000,000  -> 70,100,000..70,899,999  fresh maps for self-play / RL training; disjoint from both
Crater 1 sets (results/micro/map_gallery.json) and the layers build (7,300,000) lie outside all three."""
BLOCK, N_KINDS = 100_000, 8
TRAIN_TEACHER_BASE, SELFPLAY_BASE, EVAL_BASE = 50_000_000, 70_000_000, 90_000_000


def _rng(base): return (base + BLOCK, base + (N_KINDS + 1) * BLOCK - 1)


TRAIN_TEACHER = _rng(TRAIN_TEACHER_BASE)
SELFPLAY = _rng(SELFPLAY_BASE)
EVAL = _rng(EVAL_BASE)
RANGES = {"TRAIN_TEACHER": TRAIN_TEACHER, "SELFPLAY": SELFPLAY, "EVAL": EVAL}


def in_range(seed, r): return r[0] <= seed <= r[1]


def split_of(seed):
    for k, r in RANGES.items():
        if in_range(seed, r): return k
    return None


def selfplay_seed(n, k):
    assert 1 <= n <= N_KINDS and 0 <= k < BLOCK
    return SELFPLAY_BASE + BLOCK * n + k


def eval_seed(n, k):
    assert 1 <= n <= N_KINDS and 0 <= k < BLOCK
    return EVAL_BASE + BLOCK * n + k
