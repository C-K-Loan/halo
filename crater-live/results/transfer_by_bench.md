# Transfer score by tier and bench, paired difference to base (aggregates only, no item content)

Source: per-item graded outputs of the transfer eval (1275 items, k=8 gens per item mostly; 1765 gens per run), kept private on host privatehost / gpuhost. Score = right gens / gens (unparsed = 0), same definition as the report tables. n = items in the cell.

Paired difference = model minus base on the SAME item ids; interval = 95% percentile bootstrap over items (5000 resamples, items resampled jointly for model and base). UP / DOWN = interval excludes zero; ns = includes zero.

## Comparability (read first)

- **Base = the gpuhost base run at sampling seed 20261217 (tag basetr-base20261217, 1275 items, 1765 gens)**, the same seed as T4 u60, T4 u100, T2p_b, T5 u50 and T2 final (T2 25 is the Modal curve run). Item set identical for all 7 columns (same 1275 ids, tier and bench labels asserted equal). Pairing is by item id.
- Two older base runs stay in the CSV as extra reference rows, labelled provisional, other seeds: "base 20261206 (provisional, other seed)" (gpuhost base-eval E0) and "base 20261216 (provisional, other seed)" (run2). They are NOT used for any diff. Their All pooled scores: 0.3742 and 0.3785 (item-weighted), against 0.3676 for the seed-20261217 base. The earlier version of this file paired against the pool of those two runs (All pooled 0.3764).
- Stacks differ: T2 25 and T2 final ran on Modal (H100); the base, T4 u60, T4 u100, T2p_b, T5 u50 on gpuhost (3090). The Modal base headline 0.367 (final_table) is yet another run and is not used here. Engine/hardware differences between the Modal rows and the gpuhost base are uncontrolled.
- T2p_b and T5 u50 use the lock-v3 prompt lineage for the game, but the transfer prompt wrapper is the same base wrapper as the others.
- **Pooling weight: ITEM-WEIGHTED (the headline weighting).** Score of a tier or of All pooled = mean over its items of that item's pass rate (right gens / gens of the item), so every item counts once whether it was sampled 1 or 8 times (gen-pooled would over-weight AIME24 and AMC23). Recomputed from the stored per-item outputs (paired item bootstrap, 5000 resamples, seed 20261217; the tool regenerating this file is not in tools/; per-bench intervals can differ in the third decimal from the previous version because the resampling draw differs, flags were checked identical against the previous base).
- Intervals are per-cell and uncorrected: 17 cells x 6 models = 102 tests; a lone UP or DOWN in a small cell would be expected by chance at 5%.

## Verdict

**Significantly UP versus the same-seed base: 1 of 102 cells** (T4 u60: Near transfer / Reasoning-Gym). Significantly DOWN: 47 of 102 (previous version with the two-run base: 62; with the same-seed base the General and PHYSICS-en cells mostly lose their DOWN flag because the seed-20261217 base scores lower there).

- T2 25: UP: none. DOWN: All pooled, Maths, Maths / AMC23, Maths / GSM8K, Maths / MATH-500, Near transfer, Near transfer / ACPBench, Near transfer / SpatialEval-text.
- T2 final: UP: none. DOWN: All pooled, General, General / MMLU-Pro, Maths, Maths / AIME24, Maths / AMC23, Maths / GSM8K, Maths / MATH-500, Near transfer, Near transfer / ACPBench, Near transfer / SpatialEval-text.
- T4 u60: UP: Near transfer / Reasoning-Gym. DOWN: All pooled, Maths, Maths / AIME24, Maths / AMC23, Maths / GSM8K, Maths / MATH-500.
- T4 u100: UP: none. DOWN: All pooled, Maths, Maths / AMC23, Maths / GSM8K, Maths / MATH-500.
- T2p_b: UP: none. DOWN: All pooled, Maths, Maths / AIME24, Maths / AMC23, Maths / GSM8K, Maths / MATH-500, Near transfer, Near transfer / ACPBench, Near transfer / SpatialEval-text.
- T5 u50: UP: none. DOWN: All pooled, Maths, Maths / AIME24, Maths / AMC23, Maths / GSM8K, Maths / MATH-500, Near transfer, Near transfer / ACPBench.

## Score and paired diff per model

Cell format: score (diff vs base [lo, hi]) FLAG. Base column: score only (seed 20261217).

| cell | n items | base | T2 25 | T2 final | T4 u60 | T4 u100 | T2p_b | T5 u50 |
|---|---|---|---|---|---|---|---|---|
| All pooled | 1275 | 0.368 | 0.296 (-0.071 [-0.096, -0.046]) DOWN | 0.233 (-0.135 [-0.162, -0.108]) DOWN | 0.321 (-0.047 [-0.072, -0.020]) DOWN | 0.293 (-0.075 [-0.100, -0.049]) DOWN | 0.284 (-0.084 [-0.109, -0.059]) DOWN | 0.272 (-0.095 [-0.120, -0.069]) DOWN |
| General | 80 | 0.425 | 0.425 (+0.000 [-0.130, +0.127]) ns | 0.287 (-0.138 [-0.262, -0.013]) DOWN | 0.338 (-0.087 [-0.211, +0.036]) ns | 0.350 (-0.075 [-0.203, +0.051]) ns | 0.338 (-0.087 [-0.198, +0.025]) ns | 0.375 (-0.050 [-0.161, +0.062]) ns |
| General / MMLU-Pro | 80 | 0.425 | 0.425 (+0.000 [-0.130, +0.127]) ns | 0.287 (-0.138 [-0.262, -0.013]) DOWN | 0.338 (-0.087 [-0.211, +0.036]) ns | 0.350 (-0.075 [-0.203, +0.051]) ns | 0.338 (-0.087 [-0.198, +0.025]) ns | 0.375 (-0.050 [-0.161, +0.062]) ns |
| Maths | 445 | 0.620 | 0.499 (-0.121 [-0.160, -0.082]) DOWN | 0.417 (-0.203 [-0.246, -0.161]) DOWN | 0.478 (-0.142 [-0.183, -0.101]) DOWN | 0.448 (-0.172 [-0.214, -0.131]) DOWN | 0.489 (-0.131 [-0.172, -0.090]) DOWN | 0.452 (-0.167 [-0.207, -0.126]) DOWN |
| Maths / AIME24 | 30 | 0.037 | 0.008 (-0.029 [-0.078, +0.004]) ns | 0.000 (-0.037 [-0.085, -0.006]) DOWN | 0.008 (-0.029 [-0.060, -0.006]) DOWN | 0.021 (-0.017 [-0.050, +0.010]) ns | 0.000 (-0.037 [-0.085, -0.006]) DOWN | 0.000 (-0.037 [-0.085, -0.006]) DOWN |
| Maths / AMC23 | 40 | 0.316 | 0.166 (-0.150 [-0.234, -0.069]) DOWN | 0.138 (-0.178 [-0.267, -0.094]) DOWN | 0.163 (-0.153 [-0.238, -0.068]) DOWN | 0.188 (-0.128 [-0.228, -0.033]) DOWN | 0.141 (-0.175 [-0.253, -0.099]) DOWN | 0.156 (-0.159 [-0.232, -0.089]) DOWN |
| Maths / GSM8K | 125 | 0.880 | 0.760 (-0.120 [-0.188, -0.053]) DOWN | 0.640 (-0.240 [-0.326, -0.152]) DOWN | 0.736 (-0.144 [-0.226, -0.062]) DOWN | 0.656 (-0.224 [-0.309, -0.138]) DOWN | 0.680 (-0.200 [-0.286, -0.116]) DOWN | 0.656 (-0.224 [-0.308, -0.141]) DOWN |
| Maths / MATH-500 | 250 | 0.608 | 0.480 (-0.128 [-0.188, -0.069]) DOWN | 0.400 (-0.208 [-0.266, -0.149]) DOWN | 0.456 (-0.152 [-0.213, -0.095]) DOWN | 0.436 (-0.172 [-0.233, -0.114]) DOWN | 0.508 (-0.100 [-0.157, -0.043]) DOWN | 0.452 (-0.156 [-0.213, -0.098]) DOWN |
| Near transfer | 500 | 0.264 | 0.202 (-0.062 [-0.103, -0.018]) DOWN | 0.130 (-0.134 [-0.178, -0.089]) DOWN | 0.290 (+0.026 [-0.020, +0.073]) ns | 0.246 (-0.018 [-0.061, +0.028]) ns | 0.166 (-0.098 [-0.142, -0.054]) DOWN | 0.192 (-0.072 [-0.116, -0.028]) DOWN |
| Near transfer / ACPBench | 125 | 0.512 | 0.360 (-0.152 [-0.261, -0.043]) DOWN | 0.240 (-0.272 [-0.383, -0.156]) DOWN | 0.512 (+0.000 [-0.123, +0.121]) ns | 0.480 (-0.032 [-0.149, +0.084]) ns | 0.272 (-0.240 [-0.354, -0.122]) DOWN | 0.240 (-0.272 [-0.385, -0.159]) DOWN |
| Near transfer / Reasoning-Gym | 250 | 0.056 | 0.084 (+0.028 [-0.012, +0.072]) ns | 0.084 (+0.028 [-0.012, +0.070]) ns | 0.108 (+0.052 [+0.009, +0.096]) UP | 0.068 (+0.012 [-0.026, +0.050]) ns | 0.068 (+0.012 [-0.030, +0.053]) ns | 0.088 (+0.032 [-0.011, +0.074]) ns |
| Near transfer / SpatialEval-text | 125 | 0.432 | 0.280 (-0.152 [-0.254, -0.052]) DOWN | 0.112 (-0.320 [-0.419, -0.217]) DOWN | 0.432 (+0.000 [-0.109, +0.112]) ns | 0.368 (-0.064 [-0.176, +0.048]) ns | 0.256 (-0.176 [-0.276, -0.075]) DOWN | 0.352 (-0.080 [-0.184, +0.023]) ns |
| Physics | 250 | 0.108 | 0.084 (-0.024 [-0.068, +0.022]) ns | 0.092 (-0.016 [-0.065, +0.033]) ns | 0.096 (-0.012 [-0.057, +0.034]) ns | 0.092 (-0.016 [-0.061, +0.028]) ns | 0.136 (+0.028 [-0.016, +0.074]) ns | 0.080 (-0.028 [-0.069, +0.012]) ns |
| Physics / IPhO | 31 | 0.000 | 0.000 (+0.000 [+0.000, +0.000]) ns | 0.000 (+0.000 [+0.000, +0.000]) ns | 0.000 (+0.000 [+0.000, +0.000]) ns | 0.000 (+0.000 [+0.000, +0.000]) ns | 0.000 (+0.000 [+0.000, +0.000]) ns | 0.000 (+0.000 [+0.000, +0.000]) ns |
| Physics / JEEBench-physics | 50 | 0.180 | 0.140 (-0.040 [-0.174, +0.100]) ns | 0.140 (-0.040 [-0.186, +0.109]) ns | 0.140 (-0.040 [-0.167, +0.087]) ns | 0.160 (-0.020 [-0.151, +0.111]) ns | 0.180 (+0.000 [-0.149, +0.150]) ns | 0.140 (-0.040 [-0.164, +0.089]) ns |
| Physics / OlympiadBench-physics | 41 | 0.000 | 0.049 (+0.049 [+0.000, +0.125]) ns | 0.049 (+0.049 [+0.000, +0.125]) ns | 0.073 (+0.073 [+0.000, +0.162]) ns | 0.024 (+0.024 [+0.000, +0.081]) ns | 0.024 (+0.024 [+0.000, +0.081]) ns | 0.049 (+0.049 [+0.000, +0.122]) ns |
| Physics / PHYSICS-en | 128 | 0.141 | 0.094 (-0.047 [-0.111, +0.017]) ns | 0.109 (-0.031 [-0.106, +0.040]) ns | 0.109 (-0.031 [-0.100, +0.038]) ns | 0.109 (-0.031 [-0.103, +0.037]) ns | 0.188 (+0.047 [-0.016, +0.112]) ns | 0.086 (-0.055 [-0.119, +0.008]) ns |

Reference base rows (other seeds, provisional, not used for diffs): score by cell

| cell | base 20261217 | base 20261206 | base 20261216 |
|---|---|---|---|
| All pooled | 0.368 | 0.374 | 0.374 |
| General | 0.425 | 0.463 | 0.463 |
| General / MMLU-Pro | 0.425 | 0.463 | 0.463 |
| Maths | 0.620 | 0.634 | 0.634 |
| Maths / AIME24 | 0.037 | 0.021 | 0.021 |
| Maths / AMC23 | 0.316 | 0.312 | 0.312 |
| Maths / GSM8K | 0.880 | 0.880 | 0.880 |
| Maths / MATH-500 | 0.608 | 0.636 | 0.636 |
| Near transfer | 0.264 | 0.246 | 0.246 |
| Near transfer / ACPBench | 0.512 | 0.416 | 0.416 |
| Near transfer / Reasoning-Gym | 0.056 | 0.088 | 0.088 |
| Near transfer / SpatialEval-text | 0.432 | 0.392 | 0.392 |
| Physics | 0.108 | 0.140 | 0.140 |
| Physics / IPhO | 0.000 | 0.000 | 0.000 |
| Physics / JEEBench-physics | 0.180 | 0.120 | 0.120 |
| Physics / OlympiadBench-physics | 0.000 | 0.024 | 0.024 |
| Physics / PHYSICS-en | 0.141 | 0.219 | 0.219 |

Gens per cell: every run here has the same gens (base 20261217 included); see CSV for n_gens.

Reasoning-Gym: a single-seed gain for one model did not hold on 5 seeds (0.093 vs 0.081 base, difference within noise).
