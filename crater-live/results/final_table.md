# Final results table (write-up) - built 2026-12-13 from stored result files only (no new runs, no API, no Modal)

Companion: crater-live/results/final_table.csv (same rows, more columns: Wilson and map-bootstrap bounds, W/D/L, reply tokens, source paths).
Every number comes from a stored file (gpuhost curve_metrics.csv + raw game_score dirs pulled from gpuhost, Modal lineage1 result dirs on host privatehost, the run notes, the decision log, teacher result dirs). A cell that no file holds says "not measured" (never estimated).

## How to read it (read this first)

- **Stack offset.** gpuhost (RTX 3090, vLLM 0.32.0, bf16) scores about +0.025 to +0.035 above Modal (H100) for the same weights (T2 final: gpuhost 0.2146 vs Modal 0.1896 on a different sampling seed; see results/curve_eval/CALIBRATION.md). Noise on a 240-game score is about +-0.06 (Wilson half-width) and the offset itself is inside that noise. Compare rows only inside one comparability group (column `grp` = A..H below); never mix a gpuhost and a Modal number in one curve without saying so.
- **Groups.** A = P1 prompt, 25 rounds, 240 games, gpuhost. B = same on Modal. C = lock v3 prompt (PROMPT_LOCK sha 0fcebdf0), bazooka-only, cap 15 rounds, 240 games, gpuhost. D = P2 prompt block, 25 rounds, only 30 maps (gpuhost). E = teacher P1 240 games (paid API). F = teacher 30-map prompt tests (every test uses a different prompt). G = lock v3 40-game self-play validity gate (Modal). H = T5 training-time windows (self-play against itself, not vs bot). **Scores from different groups are NOT comparable** (different prompt, cap, map count, stack).
- **Score** = win 1, draw 0.5 vs bot:naive:12, one game per map, parity seats. The first interval is the map bootstrap 95% (the source file's own, 10000 reps; teacher 30-map files 2000 reps), the second the Wilson 95% as the source reports it. Where a source has no bootstrap ("boot n/a") only the Wilson interval is given (computed here from the games.jsonl). Own-invalid = games ended by the model's own invalid move (games / n and share).
- **Hit rate** = own shots that did direct damage to the enemy / own shots, from the shot log (shots.jsonl); it exists only for gpuhost runs and the teacher runs (Modal evals before 12-12 22:24 had no shot log, so Modal rows say "not measured"). T5 hit rate is a training-time statistic with the trainer's own definition and is not comparable with the shot-log hit rate.
- **Transfer** = pooled accuracy on the private transfer set (1275 items, temp 0.6); interval as the source gives it; seed 20261217 is the primary seed for the new lineage (20261218 = second seed). "Maths tier" = the transfer score on the maths tier only. **Maths QA** = the 40-item physics-maths QA (mul 8, sqrt 6, trig 6, chain 10+10; items fully correct, max_tokens 2000, gpuhost), results/aim_probe/*.math_qa.json.
- Transfer seeds that the source file does not record are written as such (never guessed).


## 1 BASE

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE | Base | 0 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.0042<br>boot [0.0, 0.013]<br>Wilson [0.001, 0.023] | 238 / 240 (0.992) | 0.0123 | 0.34 | 0.368 [0.341, 0.394]<br>item-weighted 0.3676; seed 20261217, gpuhost |  0.620 | 26/40 | A | 238/240 games end on the model's own invalid move; transfer = gpuhost base run at sampling seed 20261217 (basetr-base20261217, the same seed and stack as T4/T2p_b/T5; this is the paired-comparison base in crater-live/results/transfer_by_bench.md). The earlier Modal run (0.367, seed not recorded) is kept as a labelled reference row below. No P1 Modal base game run. |
| BASE_locked |  | 0 | gpuhost3090 | lock v3, cap 15, seed 0 | 240 | 0.0042<br>boot [0.0, 0.013]<br>Wilson [0.001, 0.023] | 234 / 240 (0.975) | 0.009 | 0.48 | not measured |  | 26/40 | C | same weights, lock v3 prompt; replies.jsonl saved on gpuhost; max_maps 240; not comparable with P1 25r rows |
| BASE (transfer only, Modal, reference row; not the paired base) | Base | 0 | Modal | transfer set 1275 items, cap , seed  |  |  |  | not measured |  | 0.367 [0.341, 0.394]<br>seed not recorded in report, Modal | MATH-500 0.584, GSM8K 0.88 (tier pooled not extracted) | not measured | transfer | cut-off share 0.138, unparsed 0.194, mean 1109 tok; out/base/report.json |

## 2 TEACHER (mistral-small-2603, reasoning off)

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| teacher_P1_240 |  | - | Mistral API | P1 prompt, cap 25, seed default | 240 | 0.1292<br>boot [0.09, 0.171]<br>Wilson [0.092, 0.177] | 62 / 240 (0.258) | 0.1119 | 5.97 | not measured |  | 40/40 | E | valid reply rate 0.9585; API cost 1.42 USD; cut-off replies 4; per teacher_vs_bot_240.md paired: teacher minus T2 final -0.0854 [-0.1437,-0.0271], minus T4 u50 (Modal) -0.0437 [-0.0980,+0.0104], minus T4 u100 (gpuhost) -0.0104 [-0.0625,+0.0437]; maths QA 40/40 at 2000 tok |
| teacher_P2_30 |  | - | Mistral API | P2 prompt block, cap 25, seed default (first 30 maps, ids T1-e01..) | 30 | 0.0833<br>boot [0.0, 0.183]<br>Wilson [0.026, 0.235] | 11 / 30 (0.367) | 0.2586 | 4.13 | not measured |  | not measured | F | 30-map test; teacher_P1 restricted to the same 30 ids scores 0.100 (W/D/L 2/2/26, own-invalid 7); p2_teacher_report.md. No teacher test exists on lock v3 itself. |
| teacher_P2b_30 |  | - | Mistral API | P2b prompt block, cap 15, seed default (first 30 maps, ids T1-e01..) | 30 | 0.2167<br>boot [0.083, 0.367]<br>Wilson [0.106, 0.391] | 6 / 30 (0.2) | 0.2125 | 5.57 | not measured |  | not measured | F | 30-map test; best teacher 30-map score (0.2167) but n=30, interval wide. No teacher test exists on lock v3 itself. |
| teacher_locked_v1_30 |  | - | Mistral API | earlier lock draft, cap 15, seed default (first 30 maps, ids T1-e01..) | 30 | 0.0<br>boot [0.0, 0.0]<br>Wilson [0.0, 0.114] | 25 / 30 (0.833) | 0.1042 | 1.67 | not measured |  | not measured | F | 30-map test of an earlier lock revision; superseded by v3. No teacher test exists on lock v3 itself. |
| teacher_locked_v2_30 |  | - | Mistral API | earlier lock draft, cap 15, seed default (first 30 maps, ids T1-e01..) | 30 | 0.0833<br>boot [0.0, 0.183]<br>Wilson [0.026, 0.235] | 15 / 30 (0.5) | 0.1119 | 5.0 | not measured |  | not measured | F | 30-map test of an earlier lock revision; superseded by v3. No teacher test exists on lock v3 itself. |
| teacher_p3_30 |  | - | Mistral API | P2 + aim-prompt-v3-constants, cap 15, seed default (first 30 maps, ids T1-e01..) | 4 | 0.0<br>boot n/a<br>Wilson [0.0, 0.49] | 1 / 4 (0.25) | 0.0 | 4.0 | not measured |  | not measured | F | INCOMPLETE run (no summary.json); games present are listed. No teacher test exists on lock v3 itself. |
| teacher_p4_30 |  | - | Mistral API | P2 + aim-prompt-v4-equations, cap 15, seed default (first 30 maps, ids T1-e01..) | 9 | 0.0<br>boot n/a<br>Wilson [0.0, 0.299] | 9 / 9 (1.0) | 0.1667 | 1.33 | not measured |  | not measured | F | INCOMPLETE run (no summary.json); games present are listed. No teacher test exists on lock v3 itself. |

## 3 T2 SFT (207 steps; ckpts every 25)

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T2 | SFT, 25 steps | 25 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1229<br>boot [0.085, 0.163]<br>Wilson [0.087, 0.171] | 77 / 240 (0.321) | 0.0786 | 6.51 | 0.296 [0.272, 0.321]<br>seed 20261217, Modal | 0.499 | 16/40 | A | T4 parent. 77/240 games end on own invalid. |
| T2 |  | 50 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.0979<br>boot [0.065, 0.135]<br>Wilson [0.066, 0.142] | 73 / 240 (0.304) | 0.051 | 7.83 | 0.228 [0.205, 0.251]<br>seed 20261217, Modal | 0.418 | not measured | A |  |
| T2 |  | 75 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1437<br>boot [0.104, 0.185]<br>Wilson [0.105, 0.194] | 40 / 240 (0.167) | 0.0716 | 7.9 | 0.207 [0.185, 0.23]<br>seed 20261217, gpuhost | 0.411 | not measured | A |  |
| T2 |  | 100 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1062<br>boot [0.073, 0.142]<br>Wilson [0.073, 0.152] | 65 / 240 (0.271) | 0.0872 | 6.32 | 0.212 [0.19, 0.236]<br>seed 20261217, Modal | 0.432 | not measured | A |  |
| T2 |  | 125 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1479<br>boot [0.11, 0.188]<br>Wilson [0.109, 0.198] | 28 / 240 (0.117) | 0.074 | 8.05 | 0.198 [0.178, 0.221]<br>seed 20261217, gpuhost | 0.384 | not measured | A |  |
| T2 |  | 150 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1667<br>boot [0.127, 0.208]<br>Wilson [0.125, 0.219] | 28 / 240 (0.117) | 0.0794 | 7.9 | 0.234 [0.212, 0.258]<br>seed 20261217, Modal | 0.458 | not measured | A |  |
| T2 |  | 175 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1562<br>boot [0.119, 0.196]<br>Wilson [0.116, 0.208] | 32 / 240 (0.133) | 0.0991 | 7.62 | 0.223 [0.202, 0.246]<br>seed 20261217, gpuhost | 0.456 | not measured | A |  |
| T2 |  | 200 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1542<br>boot [0.115, 0.196]<br>Wilson [0.114, 0.205] | 30 / 240 (0.125) | 0.1154 | 7.48 | 0.23 [0.207, 0.254]<br>seed 20261217, gpuhost | 0.428 | not measured | A |  |
| T2 | SFT, 207 steps | 207 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.2146<br>boot [0.167, 0.265]<br>Wilson [0.167, 0.271] | 21 / 240 (0.087) | 0.0902 | 8.06 | 0.233 [0.21, 0.256]<br>seed 20261217, Modal | 0.417 | 18/40 | A | SFT end (207 steps). Modal game result of the same weights is in section 3b. |

## 3b T2/A/T4-u50 evaluated on Modal

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T2 | SFT, 207 steps | 207 | Modal | P1 prompt, cap 25, seed tag s20261217 (NOT sampling seed 0) | 240 | 0.1896<br>boot [0.146, 0.235]<br>Wilson [0.145, 0.244] | 27 / 240 (0.113) | not measured | 7.82 | 0.233 [0.21, 0.256]<br>seed 20261217, Modal | 0.417 | 18/40 | B | Modal T2 final seed-0 file does not exist; this file is a different sampling seed (teacher_vs_bot_240.md). No shot log on Modal. Transfer seed 20261218: 0.225 [0.202,0.248] (row below) |
| T2 (transfer only) | SFT, 207 steps | 207 | Modal | transfer set 1275 items, cap , seed  |  |  |  | not measured |  | 0.225 [0.202, 0.248]<br>seed 20261218, Modal | 0.448 | not measured | transfer |  |
| T2 | SFT, 25 steps | 25 | Modal | P1 prompt, cap 25, seed 20261218 (STATUS: step-25 parent line) | 240 | 0.1<br>boot [0.067, 0.138]<br>Wilson [0.068, 0.144] | 78 / 240 (0.325) | not measured | 6.25 | 0.3 [0.274, 0.325]<br>seed 20261218 (per STATUS 12-12 18:03; file does not record it), Modal |  | 16/40 (gpuhost) | B | transfer seed per STATUS: 0.300 here (seed 20261218 per STATUS) vs 0.296 for seed 20261217 (curve); the arms file does not record the transfer seed, shown as 20261217 by default = see this note: treat as 20261218 |
| A1 |  | final | Modal | P1 prompt, cap 25, seed default (0) | 240 | 0.1938<br>boot [0.15, 0.24]<br>Wilson [0.149, 0.248] | 0 / 240 (0.0) | not measured | 9.83 | 0.0 [0.0, 0.0]<br>seed not recorded in file (assumed 20261217), Modal |  | not measured | B | valid 0.999; mean reply 87 tok; transfer 0.000 = answers without reasoning; Modal transfer seed not recorded in file (STATUS: primary) |
| A2 |  | final | Modal | P1 prompt, cap 25, seed default (0) | 240 | 0.1729<br>boot [0.129, 0.219]<br>Wilson [0.13, 0.226] | 0 / 240 (0.0) | not measured | 9.27 | 0.005 [0.002, 0.009]<br>seed not recorded in file (assumed 20261217), Modal |  | not measured | B | valid 1.00; mean reply 100 tok; transfer 0.005; Modal transfer seed not recorded in file (STATUS: primary) |
| T4_selfplay_f1 |  | 50 | Modal | P1 prompt, cap 25, seed default (0) | 240 | 0.1729<br>boot [0.131, 0.217]<br>Wilson [0.13, 0.226] | 14 / 240 (0.058) | not measured | 8.36 | 0.302 [0.278, 0.326]<br>seed not recorded in report (STATUS compares with the 20261217 parent 0.296), Modal | 0.478 | not measured | B | near-transfer tier 0.255 (items_C). Same checkpoint as gpuhost u50 row. |

## 4 T4 self-play (from T2 step 25, 100 updates)

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4_selfplay_f1 |  | 10 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1708<br>boot [0.129, 0.215]<br>Wilson [0.129, 0.224] | 26 / 240 (0.108) | 0.0705 | 8.77 | not measured |  | not measured | A |  |
| T4_selfplay_f1 |  | 20 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1333<br>boot [0.096, 0.175]<br>Wilson [0.096, 0.182] | 9 / 240 (0.037) | 0.0747 | 8.1 | 0.307 [0.283, 0.332]<br>seed 20261217, gpuhost | 0.463 | not measured | A |  |
| T4_selfplay_f1 |  | 30 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1896<br>boot [0.148, 0.235]<br>Wilson [0.145, 0.244] | 15 / 240 (0.062) | 0.0854 | 8.35 | not measured |  | not measured | A |  |
| T4_selfplay_f1 |  | 40 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1125<br>boot [0.077, 0.15]<br>Wilson [0.079, 0.159] | 14 / 240 (0.058) | 0.0428 | 8.81 | 0.3 [0.275, 0.325]<br>seed 20261217, gpuhost | 0.445 | not measured | A |  |
| T4_selfplay_f1 |  | 50 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1396<br>boot [0.1, 0.179]<br>Wilson [0.101, 0.189] | 19 / 240 (0.079) | 0.0743 | 8.22 | 0.31 [0.285, 0.336]<br>seed 20261217, gpuhost | 0.467 | not measured | A | candidate; ckpt step-0100 |
| T4_selfplay_f1 | SFT + self-play, 60 updates (submitted) | 60 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1667<br>boot [0.127, 0.21]<br>Wilson [0.125, 0.219] | 18 / 240 (0.075) | 0.0737 | 8.73 | 0.321 [0.295, 0.346]<br>seed 20261217, gpuhost | 0.478 | 13/40 (strict: all values right; tan-only 15/40, see math_qa_report_v2.md) | A | ckpt step-0120 |
| T4_selfplay_f1 |  | 80 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1208<br>boot [0.081, 0.163]<br>Wilson [0.086, 0.168] | 33 / 240 (0.138) | 0.0215 | 14.99 | 0.309 [0.285, 0.335]<br>seed 20261217, gpuhost | 0.478 | not measured | A | ckpt step-0160 |
| T4_selfplay_f1 | SFT + self-play, 100 updates | 100 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1396<br>boot [0.098, 0.183]<br>Wilson [0.101, 0.189] | 25 / 240 (0.104) | 0.0155 | 15.03 | 0.293 [0.268, 0.319]<br>seed 20261217, gpuhost | 0.447 | not measured | A | final; score 33.5/240 points = same as u50 by coincidence (VERIFIED two different runs, see summary) |

## 5 T4c_hp (hp-shaped reward, from T2 step 25)

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T4c_hp |  | 10 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1354<br>boot [0.096, 0.177]<br>Wilson [0.098, 0.184] | 95 / 240 (0.396) | 0.0828 | 5.73 | 0.272 [0.248, 0.296]<br>seed 20261217, gpuhost | 0.462 | not measured | A | stopped at update 20 by plan |
| T4c_hp |  | 20 | gpuhost3090 | P1 prompt, cap 25, seed 0 | 240 | 0.1313<br>boot [0.094, 0.173]<br>Wilson [0.094, 0.18] | 50 / 240 (0.208) | 0.0499 | 8.75 | 0.28 [0.256, 0.305]<br>seed 20261217, gpuhost | 0.462 | not measured | A | stopped at update 20 by plan |

## 6 T2p (lock v3 teacher set)

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T2p_a gate |  | 25 | Modal | lock v3, cap 15, seed gate | 40 |  |  | not measured |  | not measured |  | not measured | G | gate FAILED: valid reply rate 0.7647 < 0.80; 22% replies cut at 4096, mean 2504 tok (the decision log). T2p_a was never uploaded or evaluated vs bot / transfer / QA (not measured); the gpuhost 't2p25' files are T2p_b (public repo MANIFEST stage T2p_b_sft) |
| T2p_b | Physics prompt: SFT, 25 steps | 25 | gpuhost3090 | lock v3, cap 15, seed 0 | 240 | 0.1021<br>boot [0.069, 0.138]<br>Wilson [0.07, 0.147] | 118 / 240 (0.492) | 0.1427 | 3.98 | 0.284 [0.258, 0.308]<br>seed 20261217, gpuhost | 0.489 | 23/40 (7/40 cut-off) | C | evaluated 12-13 11:18-12:25 CET (jobst2p; repo/weights check: only T2p_b was ever uploaded). Rows chosen by reply length AFTER T2p_a failed its gate (disclosed selection). 118/240 own-invalid; mean reply 1629 tok; replies.jsonl saved on gpuhost raw dir; labelled T2p/T2p_locked in curve_metrics.csv |
| T2p_b gate | Physics prompt: SFT, 25 steps | 25 | Modal | lock v3, cap 15, seed gate | 40 |  | share 0.117 | not measured | 2.4 | not measured |  | not measured | G | gate PASS: valid reply rate 0.883, cut-off 5.2%; own_invalid_share = share of invalid replies in the gate (parent_eval_T2p_b.json) |

## 7 30-map P2-prompt tests (gpuhost)

| run | public name | step/update | stack | prompt, cap, game seed | n | score | own-invalid | hit rate | rounds | transfer | maths tier | QA /40 | grp | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE | Base |  | gpuhost3090 | P2 prompt block, cap 25, seed 0 | 30 | 0.0<br>boot [0.0, 0.0]<br>Wilson [0.0, 0.114] | 30 / 30 (1.0) | 0.0 | 0.33 | not measured |  | not measured | D | n=30: interval is wide; do not compare with the 240-game rows |
| T2 final |  |  | gpuhost3090 | P2 prompt block, cap 25, seed 0 | 30 | 0.2<br>boot [0.083, 0.333]<br>Wilson [0.095, 0.373] | 2 / 30 (0.067) | 0.0905 | 8.23 | not measured |  | not measured | D | n=30: interval is wide; do not compare with the 240-game rows |
| T4 u50 |  |  | gpuhost3090 | P2 prompt block, cap 25, seed 0 | 30 | 0.2<br>boot [0.083, 0.317]<br>Wilson [0.095, 0.373] | 1 / 30 (0.033) | 0.1022 | 8.0 | not measured |  | not measured | D | n=30: interval is wide; do not compare with the 240-game rows |

## 8 T5 self-play (parent T2p_b step 25, lock v3, 50 updates, training-time stats)

| window (updates) |  | games | hit rate (training def.) | off-map shot share | round-cap share | invalid share | rounds/game | reply tokens | reward |
|---|---|---|---|---|---|---|---|---|---|
| 1-10 |  | 272 | 0.150 | 0.194 | 0.018 | 0.071 | 7.305 | 968 | -0.092 |
| 11-20 |  | 224 | 0.102 | 0.245 | 0.062 | 0.103 | 7.500 | 854 | -0.002 |
| 21-30 |  | 208 | 0.089 | 0.271 | 0.067 | 0.128 | 8.207 | 773 | -0.209 |
| 31-40 |  | 176 | 0.052 | 0.292 | 0.148 | 0.186 | 9.233 | 718 | -0.261 |
| 41-50 |  | 192 | 0.064 | 0.317 | 0.130 | 0.197 | 8.703 | 735 | -0.189 |
| parent (T2p_b step 25, gate) |  | 40 | - | - | - | 0.117 | 2.400 | 1662 | - |

Source: the run notes T5 TABLE (15:02 CET, planned stop at update 50, checkpoint-100). Self-play from T2p_b step 25, lock v3. Trend: hit rate 0.150 -> 0.064, invalid share 0.071 -> 0.197, round-cap share 0.018 -> 0.130, off-map 0.194 -> 0.317, tokens 968 -> 735, reward -0.092 -> -0.189 (it got worse over the 50 updates; no checkpoint of this run was evaluated vs bot, on transfer, or on maths QA: **not measured**).

## Verification: gpuhost T4 u50 = 0.1396 and T4 u100 = 0.1396 (identical to four digits)

**Verdict: two different runs, not a copy; the equal score is a coincidence of the arithmetic.** Both are 33.5 points out of 240 (0.13958), reached differently:
- Different results: W/D/L 22/23/195 (u50) vs 32/3/205 (u100); 0 of 240 games.jsonl rows are identical; only 168 of 240 maps have the same score, the final hp matches in 26, rounds in 13; a_calls/tokens differ in all 240; mean rounds 8.22 vs 15.03; own-invalid 19 vs 25; hit rate 0.0743 vs 0.0155; shot logs 3,842 vs 7,096 shots; tokens out 1.57M vs 4.80M.
- Different hashes: games.jsonl sha256 2be57244... vs 32a9b127...; summary.json f67d4de4... vs c99015d7...; shots.jsonl e0b624ab... vs 4d778c04... (only run_config.json is equal, as it should be: same eval settings).
- Different checkpoints: vLLM served <local path> (update 50) vs .../weights/T4_selfplay_f1_100 (final, update 100); separate state dirs and vllm.log, different engine pids.
- Different times (gpuhost, 2026-12-13): u100 played 03:43-04:56 CET (76.5 min), u50 played 14:27-14:52 CET (27.4 min), games.jsonl finished_at hours 13 UTC (u50) vs 02-03 UTC (u100).
- Side note: the gpuhost-above-Modal offset is not a constant: T4 u50 is 0.1396 on gpuhost but 0.1729 on Modal (gpuhost 0.033 BELOW), while T2 final is +0.025 above (different sampling seeds compared there). Treat the offset as noise, not a correction.

## Candidate comparison line (submitted-model candidates)

All vs bot:naive:12, P1 prompt, 25 rounds, 240 games, sampling seed 0, gpuhost (group A, directly comparable with each other); transfer = seed 20261217, interval as source.

| model |  | score vs bot [map-bootstrap 95%] | own-invalid games | hit rate | transfer [95%] | maths tier | maths QA /40 |
|---|---|---|---|---|---|---|---|
| T2 final (207) |  | 0.2146 [0.167, 0.265] | 21/240 (0.088) | 0.0902 | 0.233 [0.210, 0.256] (Modal) | 0.417 | 18/40 |
| T4 u50 |  | 0.1396 [0.100, 0.179] | 19/240 (0.079) | 0.0743 | 0.310 [0.285, 0.336] (gpuhost); 0.302 [0.278, 0.326] (Modal) | 0.467 gpuhost / 0.478 Modal | not measured |
| T4 u60 (evaluated, gpuhost) |  | 0.1667 [0.127, 0.210] | 18/240 (0.075) | 0.0737 | 0.321 [0.295, 0.346] (gpuhost) | 0.478 | 13/40 (strict) |
| T2p_b (lock v3, cap 15, gpuhost: group C, NOT comparable with the rows above) |  | 0.1021 [0.069, 0.138] (W/D/L 17/15/208; BASE with the same lock 0.0042) | 118/240 (0.492) | 0.1427 | 0.284 [0.258, 0.308] (gpuhost) | 0.489 | 23/40 |

Reading: T4 u50 and u60 gain +0.07 to +0.09 on transfer over T2 final but score 0.05 to 0.075 lower vs the bot; differences of that size on 240 games are about the noise (no paired T4-vs-T2 test was run). T2p_b is on another prompt (lock v3, cap 15), so only BASE_locked (0.0042) is its reference; it ends 49% of games on its own invalid move.

## 9 Fresh-map vs-bot seeds (added 2026-12-14)

96 games per seed on fresh maps (a different fresh map set per seed; manifest hashes differ; 288 distinct maps over seeds 1-3), bot:naive:12, gpuhost 3090, tools/eval_fresh.py, results/fresh_seeds_cache/. Score = win 1, draw 0.5; interval 1 = map bootstrap 95% from the stored eval, interval 2 = Wilson 95% on the score. Group I: **not comparable with the 240-game seed-0 rows above** (other map set, n=96). All earlier sections are unchanged.

| run | public name | step/update | prompt, cap | fresh seed | n | score | W/D/L | own-invalid | hit rate | rounds |
|---|---|---|---|---|---|---|---|---|---|---|
| BASE | Base | 0 | P1 prompt, cap 25 | 1 | 96 | 0.0000<br>boot [0.0, 0.0]<br>Wilson [0.0, 0.0385] | 0/0/96 | 96 / 96 (1.000) | 0.0000 | 0.33 |
| BASE | Base | 0 | P1 prompt, cap 25 | 2 | 96 | 0.0000<br>boot [0.0, 0.0]<br>Wilson [0.0, 0.0385] | 0/0/96 | 95 / 96 (0.990) | 0.0000 | 0.23 |
| BASE | Base | 0 | P1 prompt, cap 25 | 3 | 96 | 0.0000<br>boot [0.0, 0.0]<br>Wilson [0.0, 0.0385] | 0/0/96 | 95 / 96 (0.990) | 0.0690 | 0.3 |
| T4_selfplay_f1 (submitted) | SFT + self-play, 60 updates (submitted) | 60 (ckpt step-0120) | P1 prompt, cap 25 | 1 | 96 | 0.2135<br>boot [0.1458, 0.2917]<br>Wilson [0.1434, 0.3057] | 14/13/69 | 8 / 96 (0.083) | 0.0760 | 8.82 |
| T4_selfplay_f1 (submitted) | SFT + self-play, 60 updates (submitted) | 60 (ckpt step-0120) | P1 prompt, cap 25 | 2 | 96 | 0.2135<br>boot [0.1458, 0.2917]<br>Wilson [0.1434, 0.3057] | 14/13/69 | 5 / 96 (0.052) | 0.1171 | 7.72 |
| T4_selfplay_f1 (submitted) | SFT + self-play, 60 updates (submitted) | 60 (ckpt step-0120) | P1 prompt, cap 25 | 3 | 96 | 0.1510<br>boot [0.0938, 0.2135]<br>Wilson [0.093, 0.236] | 8/13/75 | 4 / 96 (0.042) | 0.0673 | 8.48 |
| T4_selfplay_f1 |  | 20 (ckpt step-0040) | P1 prompt, cap 25 | 1 | 96 | 0.2031<br>boot [0.1302, 0.2812]<br>Wilson [0.1348, 0.2943] | 15/9/72 | 1 / 96 (0.010) | 0.0978 | 7.7 |
| T4_selfplay_f1 |  | 40 (ckpt step-0080) | P1 prompt, cap 25 | 1 | 96 | 0.1146<br>boot [0.0625, 0.1719]<br>Wilson [0.0652, 0.1936] | 7/8/81 | 8 / 96 (0.083) | 0.0605 | 8.78 |
| T2 | SFT (final, 207 steps) | 207 | P1 prompt, cap 25 | 1 | 96 | 0.1250<br>boot [0.0677, 0.1875]<br>Wilson [0.073, 0.2059] | 8/8/80 | 15 / 96 (0.156) | 0.0770 | 6.94 |
| BASE_locked |  | 0 | lock v3, cap 15 | 1 | 96 | 0.0000<br>boot [0.0, 0.0]<br>Wilson [0.0, 0.0385] | 0/0/96 | 95 / 96 (0.990) | 0.0465 | 0.45 |
| T2p_b |  | 25 | lock v3, cap 15 | 1 | 96 | 0.0365<br>boot [0.0104, 0.0729]<br>Wilson [0.0134, 0.0952] | 2/3/91 | 57 / 96 (0.594) | 0.1053 | 3.55 |
| T5_selfplay_p2 |  | 50 (ckpt step-0100) | lock v3, cap 15 | 1 | 96 | 0.0208<br>boot [0.0, 0.0521]<br>Wilson [0.0057, 0.0728] | 2/0/94 | 77 / 96 (0.802) | 0.0548 | 3.31 |

### 3-seed summary (fresh seeds 1-3, 288 games per model)

Pooled over the three seeds (equal n=96 each, so pooled score = mean of the three seed scores). Intervals: per-game pooled Wilson 95% on the score (n=288) and map bootstrap 95% (10000 resamples over the 288 distinct maps, which here equals per-game since each map is played once).

| model | per-seed scores (s1, s2, s3) | mean score | Wilson 95% | map-bootstrap 95% | W/D/L pooled |
|---|---|---|---|---|---|
| T4 u60 (submitted, ckpt step-0120) | 0.2135, 0.2135, 0.1510 | 0.1927 | [0.1513, 0.2422] | [0.1528, 0.2344] | 36/39/213 |
| Base (P1) | 0.0, 0.0, 0.0 | 0.0000 | [0.0, 0.0132] | [0.0, 0.0] | 0/0/288 |

Submitted minus base: +0.193 (intervals do not overlap). The submitted model's seed-to-seed range is 0.151 to 0.2135 (one seed lower, consistent with n=96 noise of about +-0.07). Footnotes: the gpuhost stack offset and the seed-0 240-game numbers (T4 u60 0.1667) are in the sections above; the 3-seed mean (0.193) and the 240-game seed 0 (0.167) are different map sets. Maths QA added after the table was built: T4 u60 13/40 (strict all(ok); 15/40 if trig is counted by the tan value only), see crater-live/results/math_qa_report_v2.md; Crater QA drill: crater-live/results/crater_qa_drill.md.

## Gaps (not measured)

- T2p_a (failed gate, 259 rows) was never evaluated beyond its Modal gate (valid 0.7647); the gpuhost t2p25 files are T2p_b (public repo CKL/agent-armageddon-t2p-ckpts holds only T2p_b_sft).
- T5: only the 5 training windows above and one fresh-map vs-bot run (update 50, seed 1, section 9: 0.0208); no 240-game vs-bot run, no transfer, no QA (not the submitted line).
- T4 u10 and u30 transfer; all T4/T4c hit rates on Modal (no shot log); T4c_hp u30+ (stopped at u20 by plan); transfer for T4c beyond u20.
- Base: no Modal vs-bot game file (only gpuhost). Base transfer headline = gpuhost run at seed 20261217 (0.368); the Modal base transfer run (0.367) has no recorded seed (reference row only).
- T2 final Modal seed-0 game file does not exist (gpuhost seed-0 file is used for the curve; Modal row is a different sampling seed).
- Teacher on lock v3: no test (the 30-map lock runs used earlier lock drafts, sha 00eb11b1 and b00872d4, not 0fcebdf0); teacher p3/p4 runs are incomplete (4 and 9 games).
- 3-seed spreads (queue W_S3), teacher-opponent games for the students, per-seed vs-bot spread: not run (cancelled by the author).
- Maths QA is defined for base, T2 step 25, T2 final, T4 u60 (13/40 strict, see math_qa_report_v2.md), T2p_b and the teacher; none for the other T4 checkpoints, A1, A2, T5.
- Transfer seeds unrecorded in the Modal files: base (Modal reference row), T4 u50 (Modal), A1, A2 (written as such above).

- Reasoning-Gym: a single-seed gain for one model did not hold on 5 seeds (0.093 vs 0.081 base, difference within noise).
