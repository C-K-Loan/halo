---
license: apache-2.0
base_model: mistralai/Ministral-3-3B-Base-2512
tags: [halo, crater, white-circle-halo-competition, research-checkpoint, self-play, grpo]
---
# Agent Armageddon (internal name: crater) T4 u60: Ministral 3 3B Base, SFT (25 steps) then 60 self-play updates

Long model card for the HF model repo `CKL/Ministral-3B-Armageddon-0.1`, folder `ckpt/step-0120` (the short Hub README is `competition/hf_cards/crater-t4-selfplay-ckpts.md`).

**Submitted model (FINAL_MODEL):** `CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120`, ruleset `p1`.
Base: `mistralai/Ministral-3-3B-Base-2512` @ `6f9c4b12a95b139af68670a6713616b757923735`. Licence Apache 2.0 (as the base). Weights only (6 files: model.safetensors bf16, config, tokenizer, chat template, generation config). `model.safetensors` sha256 `e6d2cd6fa0a928134222bda08b5cc5e5e73e6e116b084159db044fc8547d9246` (7,698,241,104 bytes; independently re-hashed from a fresh download, competition/submission_recipe.md section 9).

## What it is

A research checkpoint for the White Circle Halo Competition (post-training track, Mistral). It plays Agent Armageddon, a two-player simultaneous-move artillery game: each round both players write a move (walk, bazooka or grenade with angle and power) as `\boxed{...}` after reasoning step by step, and both moves resolve at once. The model is not a general assistant.

Recipe (full chain in `competition/submission_recipe.md`):
1. Base model.
2. SFT on 2180 winner replies of Mistral Small 4 (`mistral-small-2603`, reasoning off) playing itself (dataset `CKL/agent-armageddon-teacher-v1`, N1 filter, per-type trim, 3 struck maps removed). LR 1e-5 cosine, batch 32, planned 207 steps. **Only the step-25 checkpoint is used** (parent of stage 3; the 207-step model is a different model, "T2 final").
3. Halo environmental GRPO self-play (env `crater_p1_selfplay`): 128 moves per update, 2 optimizer steps per update, lr 1e-6 constant, no KL, reward win +1 / draw 0 / loss -1, invalid own reply -1.5, one episode per seat, the opponent is the current policy. **Update 60 (optimizer step 120) of a 100-update run is submitted.**
4. Prompt: the P1 prompt (boxed answer, reason step by step), round cap 25.

## Numbers

All vs `bot:naive:12` (aims properly, aim noise sd 12), 240 fixed maps of the crater15 evaluation set, one game per map, parity seats, sampling seed 0, temperature 0.6, top-p 0.95, max 4096 reply tokens, one RTX 3090 with vLLM 0.32.0, ruleset p1 (P1 prompt, cap 25, strict parser, an invalid reply ends the match). Score = win 1, draw 0.5. Interval = map bootstrap 95%. Source `crater-live/results/final_table.md`.

| model | score vs bot | own-invalid games | hit rate | transfer (private, 1275 items, seed 20261217) | maths QA /40 |
|---|---|---|---|---|---|
| Base, same ruleset | 0.0042 [0.000, 0.013] | 238/240 (0.992) | 0.012 | 0.368 [0.341, 0.394] (gpuhost, seed 20261217; Modal reference run 0.367) | 26 |
| T2 step 25 (parent) | 0.1229 [0.085, 0.163] | 77/240 (0.321) | 0.079 | 0.296 [0.272, 0.321] | 16 |
| T2 final (207 steps) | 0.2146 [0.167, 0.265] | 21/240 (0.088) | 0.090 | 0.233 [0.210, 0.256] | 18 |
| **T4 u60, step 120 (submitted)** | **0.1667 [0.127, 0.210]** | 18/240 (0.075) | 0.074 | **0.321 [0.295, 0.346]** (gpuhost) | 13 (strict; 15 if trig counts the tan value only) |
| T4 u50, step 100 | 0.1396 [0.100, 0.179] | 19/240 (0.079) | 0.074 | 0.310 [0.285, 0.336] | not measured |
| T4 u100, step 200 (after the collapse) | 0.1396 [0.098, 0.183] | 25/240 (0.104) | 0.016 | 0.293 [0.268, 0.319] | not measured |

- Own-invalid = games ended by the model's own invalid move. Hit rate = own shots that damaged the enemy / own shots (shot log). Mean rounds per game for u60: 8.73.
- Wilson 95% for the u60 score: [0.125, 0.219]. Maths tier of transfer: 0.478 (base 0.620, gpuhost seed 20261217; MATH-500 0.608 on the base).
- Fresh-map `eval_command` (`python3 crater-live/tools/eval_fresh.py --model CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120 --seed N`, ruleset p1, base on the same ruleset next to it; 96 fresh maps per seed, different maps per seed, one RTX 3090): u60 scores 0.2135 (14/13/69), 0.2135 (14/13/69) and 0.1510 (8/13/75) on seeds 1, 2, 3, mean 0.1927 (pooled 288 games: Wilson 95% [0.151, 0.242], map bootstrap [0.153, 0.234]); the base scores 0.000 on all three seeds (own-invalid games 8, 5 and 4 of 96 for u60). A different map set from the 240-game table above, so the numbers are not directly comparable. Per-seed files: `competition/eval_results/fresh_seeds/`.

## KNOWN LIMITS (read before using the numbers)

- **Strict evaluation.** An invalid reply (no box, unparsable, wrong weapon fields, cut off at 4096 tokens) ends the match as a loss for the offender. 18 of 240 games (7.5%) still end this way for u60. A tolerant parser would raise all scores; none was used for these numbers.
- **Low absolute performance.** 0.167 against a naive bot; hit rate 0.074 (about 1 shot in 14 does damage). The model is far from a good Agent Armageddon player.
- **T4 u60 is not better than T2 final against the bot.** 0.167 vs 0.215 (T2 final); the gap is inside the noise of 240 games (no paired test was run). The self-play stage mainly cut invalid endings (T2 step 25: 32% of games, u60: 7.5%) and raised transfer; it did not beat the 207-step SFT model on the game score.
- **gpuhost vs Modal offset.** Game scores here are from an RTX 3090 (gpuhost, vLLM 0.32.0). The same weights on Modal H100 differed by a few hundredths in both directions (T2 final gpuhost 0.215 vs Modal 0.190 on another sampling seed; T4 u50 gpuhost 0.140 vs Modal 0.173). Rows from the two stacks are never mixed in one comparison. Noise of a 240-game score is about +-0.06.
- **Pre-collapse snapshot, chosen after seeing curves.** The self-play run (100 updates) drifted into passive play after about update 62: hit rate fell from 0.15 (u44-61) to 0.02 (u80+), the share of shots landing off the map rose from 0.2-0.35 to 0.6-0.8, games ending on the round cap rose from 0.3% to 55%. Update 60 is the last evaluated checkpoint before that change, picked with the whole curve visible (selection effect). The run was also interrupted at update 56-57 by a map-index limit and resumed from the update-50 checkpoint after a code fix; step 120 was trained after the resume (maps statistically unchanged, competition/eval_results/t4_final_log_review.md).
- **Transfer measured on private items.** The transfer set (1275 items; maths and reasoning-QA tiers) is private and cannot be published; the number cannot be re-run by others. Transfer 0.321 is above T2 final (0.233) but **below the untrained base model (0.368, same seed 20261217 and stack)**: post-training on Agent Armageddon lowered measured transfer compared with the base, self-play recovered part of the SFT loss. One transfer seed per model (20261217); noise about +-0.012. The parent was chosen using the transfer score among 5 candidates (winner's curse applies).
- **Maths QA** (40 physics-maths items, strict all-values-correct): T4 u60 13/40 against base 26/40, T2 step 25 16/40, T2 final 18/40; the self-play model is worse than the base here. Game QA (200 held-out engine-checked questions, mean of 5 runs): 3.3% for u60, 1.5% for the base, 3.4% for T2 step 25, 7.5% for the teacher (1 run).
- **What it does NOT do.** It is not a general instruction model or a chat model (trained on one game prompt; the chat template is a plain wrapper). It does not improve reasoning, maths or QA over the base. It is not shown to be better or worse than the Mistral Small 4 teacher: the teacher scores 0.129 [0.090, 0.171] vs the bot on the same 240 games (P1 prompt, reasoning off, 26% own-invalid games), u60 scores 0.167, the intervals overlap and no paired test or head-to-head game was run for u60. No safety or alignment evaluation was done. It does not play other Agent Armageddon rulesets (lock v3, bazooka only) well; those were evaluated for a different lineage.
- **Provenance gaps.** vLLM pip freeze not captured for T2/T4; Halo git sha not captured at run time; token counts for T4 recovered from per-sample logs; checkpoint hashes for T2/T4 are upload-time or recovered (this card's step 120 hash was re-checked from a fresh download). See `competition/submission_recipe.md`.

## Use

```bash
python3 crater-live/tools/eval_fresh.py --model CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120 --seed 1    # one GPU, vLLM
```

Load with transformers as `Mistral3ForConditionalGeneration` (bf16, 458 tensors, 3.85 B parameters incl. the frozen vision tower). Serve with vLLM using the folder's `chat_template.jinja`, the P1 Agent Armageddon prompt as one user message, text ends with "Reply:".
