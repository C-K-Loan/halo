# Crater QA drill, plain condition (aggregates only)

Source: results/crater_qa/<label>__plain.rows.jsonl (run 1) and __plain__s1..s4 (4 extra sampling seeds); 200 held-out items per run. "Right" = reward > 0 (rows carry a numeric reward, no ok list). Script: tools/crater_qa_drill_analysis.py (verified on the real row format). Interval = 95% bootstrap over items (10000 resamples) of the per-item mean over the 5 runs.

| model | right per run (of 200) | mean acc | 95% CI | acc among finished | cut-off share |
|---|---|---|---|---|---|
| base | 2, 3, 4, 2, 4 | 0.015 | [0.006, 0.027] | 0.023 (658 fin.) | 0.342 |
| T4 u60 | 6, 6, 8, 8, 5 | 0.033 | [0.017, 0.052] | 0.034 (968 fin.) | 0.032 |
| SFT 25 (t2_25) | 8, 8, 6, 4, 8 | 0.034 | [0.018, 0.052] | 0.041 (827 fin.) | 0.173 |
| teacher (reference, 1 run) | 15 | 0.075 | n/a | 0.083 (181 fin.) | 0.095 |

Per family, pooled over 5 runs (right/total):

| family | base | T4 u60 | SFT 25 |
|---|---|---|---|
| damage | 0/210 | 2/210 | 1/210 |
| hit_column | 5/155 | 4/155 | 10/155 |
| move_outcome | 5/235 | 1/235 | 1/235 |
| reach_column | 1/130 | 8/130 | 3/130 |
| shot_landing | 4/270 | 18/270 | 19/270 |

Teacher per family (1 run): damage 1/42, hit_column 3/31, move_outcome 7/47, reach_column 1/26, shot_landing 3/54.

Paired (item-bootstrap of per-item mean difference):
- T4 u60 minus base: +0.018, CI [+0.000, +0.036]: borderline, lower bound exactly at zero.
- T4 u60 minus SFT 25: -0.001, CI [-0.018, +0.016]: no difference.

Verdict: all models are near floor on plain QA (1.5 to 3.4% right, teacher 7.5%). T4 u60 is slightly above base (about +1.8 points, interval touching 0) and equal to SFT 25; the clearest change is that T4 u60 almost never gets cut off (3% vs 34% for base), which is a format/length effect, not a clear knowledge gain. Gains concentrate in shot_landing and reach_column; accuracy among finished replies stays about 3 to 4%.
