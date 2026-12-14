# Submission

## Track

- Track: ft-mistral (the same project is also entered as ft-hf)
- Model: mistralai/Ministral-3-3B-Base-2512
- Category (optimization tracks): not applicable (post-training track)
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal
- Team lead: @C-K-Loan
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Ministral 3 3B Base is post-trained with Halo on Agent Armageddon (internal name: crater), a two-player simultaneous-move artillery game (terrain, wind, bazooka, grenade). Stage 1 is SFT on 2180 winner replies of Mistral Small 4 playing itself (N1-filtered teacher set, prompt P1); only the checkpoint at step 25 of the 207-step run is the parent of stage 2. Stage 2 is Halo environmental GRPO self-play (env `crater_p1_selfplay`, 128 moves per update, 2 passes, lr 1e-6, no KL, win/loss reward, the opponent is the current policy). The SUBMITTED checkpoint is update 60 (optimizer step 120) of a 100-update run: a snapshot taken before the policy collapsed into passive play (about update 62 on). The question the project asks is how much of the gain comes from SFT, RL or neither, and whether game skill transfers to reasoning benchmarks (it does not). Exact chain: `competition/submission_recipe.md`; model card: `competition/model_card_T4u60.md`. Code is in `crater-live/`, recipes in `competition/recipes/`, the evaluation in `crater-live/tools/eval_fresh.py`.

## Result

Headline (the `eval_command`, fresh maps, ruleset p1, one RTX 3090): the submitted model scores 0.1927 (mean of seeds 1, 2, 3; 96 games each; pooled Wilson 95% [0.151, 0.242], map bootstrap [0.153, 0.234]) against `bot:naive:12`, the base model 0.000 on all three seeds. Score = (wins + 0.5 draws) / games. W/D/L in brackets. Per-seed files: `competition/eval_results/fresh_seeds/`.

| model | `--model` | ruleset | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|---|
| Base | `base` | p1 | 0.000 (0/0/96) | 0.000 (0/0/96) | 0.000 (0/0/96) | 0.000 |
| **T4 u60 (submitted): SFT 25 steps + self-play 60 updates** | `CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120` | p1 | 0.2135 (14/13/69) | 0.2135 (14/13/69) | 0.1510 (8/13/75) | **0.1927** |
| T2 final: SFT 207 steps | `CKL/agent-armageddon-t2-sft-ckpts@ckpt/step-0207` | p1 | 0.1250 (8/8/80) | not run | not run | n/a (1 seed) |
| T4 u20 (step 40) | `CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0040` | p1 | 0.2031 (15/9/72) | not run | not run | n/a (1 seed) |
| T4 u40 (step 80) | `CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0080` | p1 | 0.1146 (7/8/81) | not run | not run | n/a (1 seed) |
| Base, lock3 ruleset (not submitted line) | `base --ruleset lock3` | lock3 | 0.000 (0/0/96) | not run | not run | n/a (1 seed) |
| T2p_b: SFT, 150 lock-v3 rows, 25 steps (not submitted line) | `CKL/agent-armageddon-t2p-ckpts@ckpt/step-0025` | lock3 | 0.0365 (2/3/91) | not run | not run | n/a (1 seed) |
| T5 u50: self-play from T2p_b (not submitted line) | `CKL/agent-armageddon-t5-ckpts@ckpt/step-0100` | lock3 | 0.0208 (2/0/94) | not run | not run | n/a (1 seed) |

Only the submitted model and the base were run on all three seeds; the other rows have one seed and show nothing beyond that seed. Fresh maps are different for each seed (288 distinct maps over the three seeds).

Stored 240-game fixed-map evaluation (a different map set: fixed maps of the crater15 evaluation set, one game per map, parity seats, sampling seed 0, one RTX 3090, vLLM 0.32.0, ruleset p1 = P1 prompt, cap 25, strict parser; source `crater-live/results/final_table.md`; map-bootstrap 95% interval). "Invalid replies" is the share of all replies that were invalid; "own-invalid games" is the number of games ended by the model's own invalid move.

| model | score vs bot:naive:12 | own-invalid games | invalid replies | hit rate | transfer (private, 1275 items) | maths QA /40 (strict) | game QA (200 q, 5 runs) |
|---|---|---|---|---|---|---|---|
| Base | 0.0042 [0.000, 0.013] | 238/240 | 74.6% | 0.012 | 0.368 [0.341, 0.394] | 26 | 1.5% |
| Teacher (Mistral Small 4, reasoning off) | 0.1292 [0.090, 0.171] | 62/240 | 4.2% | 0.112 | not measured | 40 (of 40) | 7.5% (1 run) |
| T2 step 25 (parent) | 0.1229 [0.085, 0.163] | 77/240 | 4.7% | 0.079 | 0.296 [0.272, 0.321] | 16 | 3.4% |
| T2 final (207 steps) | 0.2146 [0.167, 0.265] | 21/240 | 1.1% | 0.090 | 0.233 [0.210, 0.256] | 18 | not measured |
| **T4 u60 (submitted, step 120)** | **0.1667 [0.127, 0.210]** | 18/240 | 0.9% | 0.074 | **0.321 [0.295, 0.346]** | 13 | 3.3% |
| T4 u50 (step 100) | 0.1396 [0.100, 0.179] | 19/240 | not extracted | 0.074 | 0.310 [0.285, 0.336] | not measured | not measured |
| T4 u100 (final, after the collapse) | 0.1396 [0.098, 0.183] | 25/240 | 0.7% | 0.016 | 0.293 [0.268, 0.319] | not measured | not measured |

No positive transfer: the submitted model is above T2 final on transfer but below the base (0.321 vs 0.368, same seed 20261217 and stack; the loss is in maths, 0.620 to 0.478). Game QA (6,700 engine-checked questions, 200 held out, evaluation only) is 3.3% for the submitted model against 1.5% for the base. Each model is evaluated under the ruleset it was trained on (`--ruleset`): `p1` = original P1 prompt, grenade allowed, cap 25, strict parser (T2, T4); `lock3` = prompt lock v3, bazooka only, cap 15, tolerant parser (T2p_b, T5; not the submitted model). The base model is run on the same ruleset next to each model.

## How to reproduce

Full guide with every command, pins and what is private: `crater-live/REPRODUCE.md`. Short form:

```bash
# evaluation only (1 GPU; needs vLLM and CUDA; --fake runs the whole path without a model; with a running completions server use --url)
python3 crater-live/tools/eval_fresh.py --model CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120 --seed 1   # base model: --model base; seeds 1, 2, 3
```

One GPU (measured on an RTX 3090, 12.8 to 17.5 minutes per seed for the submitted model and about 6 for the base, including vLLM start; the map draw and scoring are seconds). The eval_command downloads only public Hub models; the checkpoint repo is public.

Training chain (details, seeds, pins: `crater-live/REPRODUCE.md`):

- Base: `mistralai/Ministral-3-3B-Base-2512` @ `6f9c4b12a95b139af68670a6713616b757923735`. Halo v1.3.0 + our overlay (`halo/`), images `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `...:vllm-0.32.0-1.3.0`.
- Data: 2180-row SFT set `sft_n1_273.jsonl` in the Hugging Face dataset repo `CKL/agent-armageddon-teacher-v1` (not in git because of its size). Regeneration (Mistral API, about 17 USD, not deterministic): `python3 -m crater15.dataset_gen run --go ...` then `crater15.export_n1`, `crater15.cap_n1` (see REPRODUCE.md).
- Stage 1 SFT: `bash crater-live/tools/train_stage.sh sft T2_sft competition/recipes/T2_sft.yaml <RUN_DIR_T2> - crater-live/results/crater15_dataset/sft_n1_273.jsonl`; keep checkpoint-25.
- Stage 2 self-play GRPO: `PARENT_CKPT=<RUN_DIR_T2>/ckpt/checkpoint-25 CUDA_VISIBLE_DEVICES=0,1 VLLM_CMD="vllm serve" bash crater-live/tools/train_stage.sh rl T4_selfplay competition/recipes/T4_selfplay.yaml <RUN_DIR_T4> <RUN_DIR_T2>`; submitted model = checkpoint-120 (update 60). Modal form: `modal run crater-live/tools/modal_app.py::run_stage --stage T2_sft|T4_selfplay --run-id lineage1`.
- Not publicly reproducible: the transfer (1275 items) and maths-QA numbers use private, licence-restricted items; the code is in `crater-live/probe/`. Retraining is not bit-identical (one crash and resume in the original run); the evaluation of the public checkpoint is exactly reproducible.
- The 240-fixed-map numbers use `crater-live/results/crater15_eval/manifest.json` and `crater-live/tools/game_score/`; the stage commands are in `crater-live/REPRODUCE.md` section 6.

## What it builds on

- Models: `mistralai/Ministral-3-3B-Base-2512` @ `6f9c4b12a95b139af68670a6713616b757923735` (Mistral AI, Apache 2.0); Mistral Small 4 (`mistral-small-2603`, via the Mistral AI API) as the data teacher.
- Datasets: our own teacher set `CKL/agent-armageddon-teacher-v1`; evaluation items from 12 public benchmarks (MATH-500, GSM8K, AIME24, AMC23, MMLU-Pro, ACPBench, Reasoning-Gym, SpatialEval, IPhO, JEEBench, OlympiadBench, PHYSICS), evaluation only, never trained on (list in README.md Appendix C).
- Methods: Halo (White Circle) competition branch with Halo 1.3.0 images; SPIRAL (arXiv 2506.24119) self-play recipe and RL hyperparameters; GameSmith (arXiv 2610.13995) SFT hyperparameters.

## Platforms used

- Modal: every training stage (SFT 1 H100; self-play GRPO 2 H100: trainer plus vLLM rollout server) via Halo 1.3.0 in a Modal image; credit metered about 195 USD of 230 USD for the whole project (the submitted model alone about 45 to 50 USD for a minimal rerun: 25 SFT steps plus 60 self-play updates).
- Mistral AI API: teacher data generation with `mistral-small-2603`, about 17 USD logged in total (locked-v3 set 8.66 USD).
- Hugging Face Hub: checkpoints (`CKL/agent-armageddon-*-ckpts`) and datasets (`CKL/agent-armageddon-teacher-*`).
- Hugging Face Spaces (ZeroGPU): the playable demo `CKL/agent-armageddon-play` and the report `CKL/agent-armageddon-report`, both deployed from `crater-live/hf_spaces/` of this repo.
- GitHub: private work repository and this public fork.
- Local RTX 3090 (own workstation): all evaluation games, transfer and QA runs, the eval_command timings above.
- Claude Code (agents): coding, orchestration and log review.

## Limits

Strict evaluation: an invalid reply ends the match (4 to 8 percent of games for T4 u60: 8, 5 and 4 of 96 on the fresh seeds, 18 of 240 on the fixed maps). Hit rate is low (0.074). On the fixed maps T4 u60 scores 0.05 below T2 final (0.167 vs 0.215, inside the noise of 240 games); T2 final was run on one fresh seed only (0.125 vs 0.214 for T4 u60 on the same seed). The RTX 3090 and Modal (H100) numbers differ by a few hundredths and are not mixed. The self-play run collapsed into passive play after about update 62; update 60 is a pre-collapse snapshot chosen after seeing the curve. Transfer (private items, not published) is above T2 final but below the untrained base (0.321 vs 0.368), maths QA is 13/40 against 26/40 for the base: no positive transfer. One training run per arm, no training-seed spread. See `limitations` in `submission.yaml` and `competition/model_card_T4u60.md`.

## Acknowledgment

- Rules read and accepted by: <!-- the author to fill: @github-handle, YYYY-MM-DD -->
