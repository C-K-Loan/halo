# Crater 1.5 evaluation map set (never seen in training)

240 maps, 30 per type T1..T8, ids `T1-e01` .. `T8-e30` (e = evaluation; teacher training maps are `T1-g01` .. `T8-g30`). The evaluation set is the same for every model, always. It is never used for teacher data, SFT, question-stage positions or self-play training.
Decision (the author, the first N=30 maps per type are the teacher training maps; a second set of 30 per type is the eval set.

## Seed ranges (constants in `crater15/seed_ranges.py`; seed = base + 100000*n + k, n = type 1..8, k = draw counter)
| set | seeds | use |
|---|---|---|
| TRAIN_TEACHER | 50,100,000 .. 50,899,999 | teacher generation maps (`results/crater15_dataset/manifest.json`; the alternating dataset uses the same seeds) |
| EVAL | 90,100,000 .. 90,899,999 | this set (`manifest.json` here) |
| SELFPLAY | 70,100,000 .. 70,899,999 | fresh maps for self-play / RL training (no earlier self-play range existed; Crater 1 sets and the layers build lie outside all three) |

## Manifest
`manifest.json`: per map id, type, seed, start positions, ground heights, wind round 1, mines, crates, `terrain_hash` (sha1[:12] of heights, as the training manifest), `map_hash` (sha256 of terrain + sorted mines + sorted crates + starts), full `heights`; plus failures per type, redraws and closest-pair distances.

## How a map is accepted (per type, k = 0, 1, 2, ..)
1. start validity (`dataset_maps.check_start`): ground on x-2..x+2, >= 6 from the edge, worms >= 16 apart, mines >= 8 from both worms, no instant-death probe;
2. terrain not already in the eval set; 3. not a near-duplicate of any training map.

Near-duplicate = same type AND (terrain MAE <= 1 over the 120 columns, OR both worms' starts within 2 columns AND MAE <= 2); exact `map_hash` equality counts across types. T7 (cells) exception: the MAE <= 1 branch is dropped,
because cells are a flat floor with thin walls (half of all training T7 pairs have MAE <= 1, so the rule would reject nearly every draw); T7 needs the same-starts branch.
Rejected draws are counted in `failures`; near-duplicates of training maps are listed in `redraws` (with the training id and distance).

## Regenerate
`python3 -m crater15.eval_maps build` (deterministic, byte-identical manifest; `check` re-validates). Tests: `python3 crater15/tests/test_seed_guard.py`.

## Enforcement: `crater15/seed_guard.py`
`assert_no_eval_leak(inputs)` (paths to .json/.jsonl/dirs, parsed objects, manifests; checks eval-range seeds, eval hashes, exact maps and near-duplicates), `training_set_hashes()`, `load_manifests()`, `assert_selfplay_seeds_ok(seeds)`.
Already hooked (additive, output unchanged): `dataset_export.export()` (SFT export).
CALL THIS before starting (not hooked; alt_*.py are live and untouched):
- `alt_dataset_gen` / `alt_export`: `from crater15 import seed_guard; seed_guard.assert_no_eval_leak([manifest] + [r["meta"] for r in rows])` before writing the export; `assert_no_eval_leak(manifest)` at start of generation.
- teacher gen / `dataset_gen`: `seed_guard.assert_no_eval_leak(manifest)` after building the manifest.
- question-stage position files: `seed_guard.assert_no_eval_leak("path/to/positions.json")`.
- SFT / RL trainers (before the first step): `seed_guard.assert_no_eval_leak(["train.jsonl", "maps.json"])`.
- self-play map lists: `seed_guard.assert_selfplay_seeds_ok(seeds)` and `seed_guard.assert_no_eval_leak(seeds_or_maps)`; draw them with `seed_ranges.selfplay_seed(n, k)`.
