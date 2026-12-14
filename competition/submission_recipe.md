# Submission recipe: exact chain to reproduce the submitted model (written 2026-12-13, from stored files only: no new runs, no API, no Modal)

**Submitted model:** `CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120` = T4_selfplay_f1 update 60 = optimizer step 120, ruleset p1 (the author decision,.
Chain: `mistralai/Ministral-3-3B-Base-2512` @ `6f9c4b12a95b139af68670a6713616b757923735` -> T2 SFT, kept checkpoint at step 25 of a 207-step run -> T4 self-play GRPO, 60 updates (of a planned 100) -> checkpoint-120.
Model card: `competition/model_card_T4u60.md`. Numbers: `crater-live/results/final_table.md`. Provenance details: `competition/eval_results/provenance_recovered_T2_T4.md`, `competition/eval_results/t4_final_log_review.md`.

## 1. Base model
`mistralai/Ministral-3-3B-Base-2512`, revision `6f9c4b12a95b139af68670a6713616b757923735` (hub head at the time; `competition/eval_results/base_model_provenance.md`; pinned as `model_revision` in `T2_sft.yaml`). consolidated.safetensors sha256 `ef360c7ab1c4d3f4d4c426f6038dc2979e7e7ef4d5f016c6b23bd435f94202f8`.

## 2. Data (stage 1)
- Teacher: Mistral Small 4 (`mistral-small-2603`, reasoning off) playing both seats of Agent Armageddon (internal name: crater) against itself, simultaneous-move game, prompt P1 (boxed answer, reason step by step), round cap 25 (manifest `round_cap`), 8 map types T1..T8. API cost of the whole set about 17 USD for all teacher work (locked-v3 set 8.66 USD of it; the v1 set is the smaller part; per-game cost in `results/crater15_dataset/cost.json`).
- Dataset repo: `CKL/agent-armageddon-teacher-v1` (Hugging Face dataset repo, public for the submission). Local copy and generator: `results/crater15_dataset/` (`manifest.json`, `sft.jsonl`), code `crater15/` (`dataset_maps.py`, `export_n1.py`, `seed_guard_unified.py`), maps from the seed range 50,000,000+ (disjoint from eval 90M, fresh-eval 60M, self-play 70M).
- Counts, in order:
  1. 712 games finished (manifest: 713 entries, 1 struck at the manifest level), 142 dropped as draws, 570 kept games, **3357 rows** (`sft.jsonl`, sha256 `5c892bf5c85b33f49c12bc06f40744494142e7acd5586f74e59dc778e3e34bb9`). Rows are the winner's replies (one per round).
  2. **N1 filter** (`results/crater15_dataset_filter/compute.py`, `row_ok("N1")`): drop a row whose shot did more damage to the own worm than to the enemy (self-damage > enemy damage). 659 rows dropped -> **2694 rows**, 569 games (`sft_n1.jsonl`, sha256 `15074dfcecdb6744fd8bf715bcbd2f81f69b7827374207641936b4265a3c0f9a`).
  3. **Struck maps** (`results/struck_maps.json`): 3 maps struck as scene-level near-duplicates of evaluation maps and excluded from every export: `T7-g47` (seed 50700084), `T7-g50` (50700088), `T7-g77` (50700159). (The N1 manifest shows `struck_rows 4` for T7-g47 at the time of that export; later strikes were re-exported,.)
  4. **Per-type cap** (`sft_n1_273.jsonl`, rule: per type the first N whole games in dataset order with cumulative rows closest to 273): T1 273, T2 271, T3 272, T4 273, T5 272, T6 274, T7 272, T8 273 rows -> **2180 rows**, sha256 `4d5b29e0aa847ee4e474b719511a1614f6a39040c235d3625d80fad3c4422201` (re-checked locally 2026-12-13), row_ids sha256 `2825366758c188416e45da7b87019d736054981f564309648f52fae4890f272c`. This file is the training set of T2.
- Row format: `{messages: [user prompt (P1 text + state), assistant reply (reasoning + \boxed{move})], meta}`, rendered through one base-model wrapper chat template (`crater15/base_wrapper.py`: prompt + "\n\nReply:\n" + reply + `</s>`), `train_on_completions_only` with `assistant_message_template: "Reply:\n"`.

## 3. SFT config (T2, stage `T2_sft`; local `results/configs/T2_sft.yaml`, sha256 `66815586d2f520719ed1...` file as committed; the resolved Volume copy has the placeholders filled and sha `af31eba17cb6239e666348e7d54afd0278bd49baf29a1c3276ff70a1cf8ff413`)
- Halo `scripts/training/sft.py`, 1 GPU (H100), full fine-tune, vision tower and projector frozen, bf16, flash_attention_2, no packing, max_length 8192.
- LR 1e-5, cosine schedule, warm-up 0.03 (= ratio of steps, about 6 steps), weight decay 0, max grad norm 1.0, 3 epochs, per-device batch 4 x gradient accumulation 8 = **batch 32**, 2180 rows -> 69 steps per epoch -> **207 steps**.
- Seeds: `seed` 20261212, `data_seed` 20261213. Weights-only checkpoint every 25 steps (`save_only_model`).
- Run: 207 steps in 37.9 min, 3.00 USD (STATUS 12-12 09:59); SFT loss step 1 0.836, step 25 (mean of last 5) 0.538, step 207 0.251.
- **Checkpoint used downstream: step 25** (`CKL/agent-armageddon-t2-sft-ckpts@ckpt/step-0025`, model.safetensors sha256 `179aa5db78391d4db9045013228b9a1140d5316cd1bb3e4e2657a240a543254e`). It is a MID-RUN snapshot: at step 25 the cosine LR was still about 0.98e-5 (not annealed), and the run was continued to 207 only for the T2-final comparison. Chosen by the parent rule of earliest candidate with valid-reply share >= 0.90 (0.943) and better transfer than the final (0.296 vs 0.233), among 5 candidates with one transfer seed each (selection effect disclosed). Games ending invalid at that checkpoint: 55% (40-game gate), 32% (240 games, gpuhost).

## 4. Self-play config (T4, queue stage `T4_selfplay`, Volume dir `W/stages/T4_selfplay_f1`; `results/configs/T4_selfplay.yaml`, resolved-config sha256 in the HF MANIFEST `2e5e6c7f72b0345a404b0e265da6b1adae78b221ef7f149db75e1f43d1247525`)
- Halo `scripts/training/grpo/environmental.py`, 2 GPUs in one Modal container: trainer on GPU 0, vLLM rollout server on GPU 1 (`--seed 20261214`), weights pushed to the server every optimizer step.
- Parent: the T2 step-25 weights (`/mnt/crater/W/stages/T2_sft/ckpt/checkpoint-25`), full fine-tune (`use_peft: false`), vision tower frozen.
- Environment `crater_p1_selfplay` (`crater_p1/halo_env.py`, `core.py`): **prompt P1** (the teacher prompt byte for byte), round cap **25** (`max_turns: 25`, `cap: 25`), one episode per seat (two seats of a game share a map, `episodes_per_map: 2`), **opponent = the current policy** served by the same vLLM server (temperature 1.0, top-p 1.0, 4096 tokens), `valid_starts: true`, maps from the self-play seed range 70,100,000..70,899,999, `run_seed` **20261215**.
- **Reward** (SPIRAL payoff of the own seat, identity transport, no extra shaping): win +1, draw 0, loss -1; own invalid reply or cut-off -1.5 and the match ends; opponent invalid +0.5; both invalid -1.5. An opponent HTTP failure invalidates the episode (no reward).
- GRPO: `loss_type: dapo`, `beta: 0.0` (**no KL**), `epsilon: 0.2`, `scale_rewards: none`, `drop_degenerate_groups: true`, `num_generations: 16` (one group = a block of 16 episodes), `moves_per_update: 128` (whole games collected until at least 128 moves, exactly 128 reply rows kept at random), `num_iterations: 2` (**2 passes** over the kept rows = 2 optimizer steps per update), per-device batch 1 x gradient accumulation 16, `steps_per_generation: 16`, `max_grad_norm: 1.0`, **learning rate 1e-6 constant**, no warm-up, weight decay 0, bf16, rollout sampling temperature 1.0 / top-p 1.0 / max 4096 tokens, `train_on_sampled_tokens: true`.
- Seeds: trainer `seed` 20261212, `data_seed` 20261213, vLLM 20261214, environment `run_seed` 20261215 (seed table `results/configs/seeds.yaml`).
- Units: `max_steps: 200` optimizer steps = 100 updates; checkpoints weights-only every 20 steps (= every 10 updates); rolling full state every 20 steps; **update 60 = optimizer step 120 = `checkpoint-120`**. The run continued to update 100 (step 200); only step 120 is submitted.
- Update 60 sits 60 x 128 = 7680 kept reply rows in; own reply tokens summed over updates 1-60 (one of the two optimizer steps per update, recovered from per-sample logs): 7,287,626 (x2 passes about 14.6M), `results/t4_tokens_seen.csv`. num_attended_tokens_seen was not logged for T4.

## 5. The crash and the resume (what step 120 went through)
- Attempt 1 (fresh, launched 2026-12-12 17:08 CET from the step-25 parent) ran to optimizer step 111, then died at update row 112 (22:17 CET): `crater_p1.core.selfplay_map` refused the map index (`self-play map range exhausted (update 112)`: 14,285 games per run at stride 7). The last full-state checkpoint was `checkpoint-100` (update 50).
- Attempts 2 and 3 resumed from `checkpoint-100` and failed at the same refusal (rc 1 at 20:50Z and 21:17Z).
- **Fix ("wrap fix", `tests/test_p1_map_wrap.py`)**: for stride > 1 the candidate index wraps modulo the block (`k = (7m + j + offset) mod 100000`) instead of raising; indices below the old limit are unchanged, so the resume is deterministic with respect to maps. All wrapped seeds stay inside 70,100,000..70,899,999 seed guard passes). Verified `competition/eval_results/t4_final_log_review.md`): map statistics before and after are the same; repeats only start at m >= 14,286.
- Attempt 4 (21:33Z = 22:33 CET, halo-private HEAD `589e13032e04f935ee9c778983d822577e900f0c`) resumed from `checkpoint-100` with the full state in the same stage dir and ran updates 51..100, rc 0 at 01:55:29Z (02:55 CET 12-13). **Step 120 (update 60) was produced by attempt 4.** The updates 51-56 of attempt 1 (before the crash) were discarded (rows kept as SUPERSEDED_pre_resume). The run is therefore not a single uninterrupted trajectory: the weights at u50 are from attempt 1, everything after from the resume (the RNG of the resumed run is not bit-identical to an uninterrupted run).

## 6. Evaluation of the submitted checkpoint (not part of training)
gpuhost RTX 3090, vLLM 0.32.0, bf16: 240 fixed maps vs `bot:naive:12`, P1 prompt, cap 25, temperature 0.6, top-p 0.95, 4096 tokens, sampling seed 0: score 0.1667 [boot 0.127, 0.210; Wilson 0.125, 0.219], own-invalid 18/240, hit rate 0.0737, 8.73 rounds, transfer 0.321 [0.295, 0.346] (seed 20261217), maths tier 0.478. Base (same ruleset) 0.0042. See the model card for the comparison table and the limits. Fresh-map eval_command (3 seeds): not landed when this was written.

## 7. Software stack
- Halo tag `v1.3.0` (halo-private `git describe` = v1.3.0-102-g1277b485); trainer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (tag digest read 2026-12-13: `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`), with our overlay files mounted over `/workspace` (list `OVERLAYS` in `tools/modal_app.py`; last overlay commit `3a121652`). Modal image ids used: T2 `im-3jnG0F13EJiWicw68LMwGn`; T4 attempt 4 `im-Kazp0kzZYPHyAQgW51JUFL` (attempt 1 `im-4UlGNu1k6RrVtoBwFOkrEi`, attempts 2-3 `im-0N1wZ2L2jF5OqbzwUuiG48`).
- Rollout server: vLLM **0.32.0** from `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (tag digest 2026-12-13 `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`), copied to `/opt/vllm-env`; version confirmed from `W/stages/T4_selfplay_f1/vllm.log` (attempt 4 only).
- Trainer pip freeze (captured at run time, 394 packages, identical T2 and T4): torch 2.11.0+cu130, transformers 5.24.1, trl 1.14.2, peft 0.22.0, accelerate 1.11.0, ray 2.58.0, safetensors 0.8.0, tokenizers 0.23.1, liger_kernel 0.8.4, numpy 2.4.6; NCCL 2.31.2.
- Hardware: Modal H100 (T2: 1 GPU; T4: 2 GPUs in one container). Evaluation: RTX 3090 (gpuhost), vLLM 0.32.0.
- Agent Armageddon code: tree sha256 T2 `6409c1e2...a1ab` (385 files); T4 attempt 4 `823c7995...3517` (full values in `W/stages/*/provenance/run_provenance*.json`, tar snapshots on the Volume).

## 8. Cost and wall time (from logs; no per-stage invoice exists)
| stage | wall | cost | source |
|---|---|---|---|
| T2 SFT (207 steps, 1 GPU) | 37.9 min | 3.00 USD | STATUS 12-12 09:59 |
| T2 gate (40 games) | 5.8 min | 0.46 USD | same |
| T4 self-play, whole 100-update run, 4 attempts, 2 GPUs | ledger 33,901 s of the 45,000 s cap (9.4 h); per update about 4.5-5.5 min (u1 342 s, u1-50 in 3.75 h) | no per-stage figure logged. CALC at the planning rate 4.75 USD/GPU-h x 2 GPUs x 9.4 h = about 89 USD (an estimate, not a metered number); the metered account total rose from about 40 USD (12-12 17:21) to 138.9 USD (12-13 03:48) over the same window but includes the parallel A1/A2 SFT, the T2 curve and the T4 u50 evaluation | STATUS.md, `competition/eval_results/t4_final_log_review.md` |
| T4 up to update 60 only (the submitted point) | roughly 60% of the above (the first 50 updates took 3.75 h; the resumed updates 51-60 about 1 h after the 22:45 restart) | about 55 USD by the same CALC (estimate) | derived |
| earlier aborted T4 from T2 final (12 updates) | 58 min | about 9.98 USD ledger | STATUS 12-12 16:19 (not part of the chain) |
Account level: Modal usage limit 230 USD; metered about 195 USD at the end (STATUS, 12-13 22:56). Teacher data API cost about 17 USD in total across all sets.

## 9. Checkpoint integrity (independent re-hash, 2026-12-13 23:00 CET)
Downloaded `CKL/Ministral-3B-Armageddon-0.1` folder `ckpt/step-0120` anonymously with `huggingface_hub` (v2.6.0) into an empty directory (all 6 files), sha256 of every file computed locally, compared with (a) the HF LFS oid, (b) the repo `MANIFEST.json`, (c) `competition/eval_results/checkpoint_sha256_T2_T4.csv`:
| file | bytes | sha256 (local) | HF LFS oid | MANIFEST | csv |
|---|---|---|---|---|---|
| model.safetensors | 7,698,241,104 | `e6d2cd6fa0a928134222bda08b5cc5e5e73e6e116b084159db044fc8547d9246` | MATCH | MATCH | MATCH |
| tokenizer.json | 17,078,110 | `577575622324b2e099e2648be26bdeb5e5815ffe66d7004e9e3ddbf421db6bf1` | MATCH | MATCH | n/a (= base tokenizer.json, same as all folders) |
| config.json | 1,719 | `070433a00002ab9ef59c73697ad5563e7f565832ccaa6a77957350f72e0e0ec5` | not an LFS file | MANIFEST has no hash (size only, matches) | n/a |
| chat_template.jinja | 205 | `6789d642fbd330da54178c3918dd8bf194d75c13e10199ed9426e428610cd7f2` | not LFS | size only, matches | n/a |
| generation_config.json | 127 | `d8f64d1c8a80c19e740e3f13b5acaf8f279364e3836858c3cad76f795cdfcac1` | not LFS | size only, matches | n/a |
| tokenizer_config.json | 21,305 | `cf17c4d5cd8f3ddcf5fe096d1586a59ebcc5430d4a2eca42b361002e3c99a631` | not LFS | size only, matches | n/a |
Limits of this check: it proves that the public file equals what the uploader hashed (LFS oid, MANIFEST and the csv value all derive from the upload-time hash of the Volume file, the csv value for step 120 is the LFS oid, not a separate Volume hash). It does not prove that the Volume file equals the one the training wrote; for T4 only step 200 has a training-time hash (`full_state_manifest.json`, "sampled", not full), and the T2/T4 steps 207 and 160 were re-streamed from the Volume after the run and matched. For the 5 small files there is no earlier hash on record, so this is their first full hash.
Weights loadability (header read only, no model load): safetensors header 61,000 bytes, `format: pt`; 458 tensors, all BF16; 3,849,090,048 parameters (language_model 236 tensors, vision_tower 216, multi_modal_projector 6); every tensor's `data_offsets` span equals shape x 2 bytes; last offset + header = file size exactly (7,698,241,104); `config.json`: `Mistral3ForConditionalGeneration`, `mistral3`, bfloat16. A full model load was not done here (the checkpoint was served and evaluated by vLLM on gpuhost, which is the practical load test: the curve eval of u60 ran from this file).

## 10. Commands (as run; the queue wrappers fill the placeholders of the yaml and run `torchrun`)
```
# stage 1: SFT, 1 GPU, queue stage T2_sft (tools/queue_runner.py, queue results/configs/lineage_queue.yaml, run id lineage1)
modal run tools/modal_app.py::run_stage --stage T2_sft --run-id lineage1
#   inside: HALO_PERSAMPLE_LOG=1 HALO_RUN_ID=T2_sft torchrun --nproc_per_node=1 scripts/training/sft.py <T2_sft.yaml filled>
# stage 2: self-play, 2 GPUs, queue stage T4_selfplay (stage dir alias T4_selfplay_f1, PARENT_CKPT = T2_sft checkpoint-25)
modal run tools/modal_app.py::run_stage --stage T4_selfplay --run-id lineage1      # resumed with the same command after the wrap fix (full state at checkpoint-100)
#   inside: vLLM server (--seed 20261214) on GPU 1, then
#   HALO_PERSAMPLE_LOG=1 HALO_RUN_ID=T4_selfplay torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py <T4_selfplay.yaml filled>
# upload (weights only): queue stage T4_selfplay_upload + the ckpt loop -> CKL/Ministral-3B-Armageddon-0.1 (public), step folders ckpt/step-NNNN
# evaluate the submitted model
python3 crater-live/tools/eval_fresh.py --model CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120 --seed 1
```
The exact launch lines (with the filled placeholders) are in `W/stages/T2_sft/` and `W/stages/T4_selfplay_f1/` on the Volume (`config.yaml`, `stage.log`, `provenance/`), copies on the private host `~/crater-modal-stage` and in the private HF repo `CKL/agent-armageddon-artifacts`.

## 11. PROVENANCE GAPS (stated openly)
1. **vLLM pip freeze not captured for T2 or T4** (no `pip_freeze_vllm.txt`; `python_vllm` was recorded as `/bin/bash`). Only the vLLM version 0.32.0 is confirmed (from the attempt-4 log). The closest recorded freeze is that of the T4c_hp stage (rebuilt overlay of 12-13, not the T2/T4 image): treat as approximate.
2. **Halo git sha not recorded at run time** (halo not a git repo in the container). Recovered after the run from halo-private history: tag v1.3.0 plus overlay files at commit `3a121652`; HEADs at T2 start `3c49c3e4...`, T4 attempt 1 `53d81376...`, attempt 4 `589e1303...`. Whether the overlay in the built image equals that commit is inferred (no later change to the overlay files), the image itself was not opened. Registry digests are "tag digest read on 2026-12-13", not proven equal to what Modal pulled at run time.
3. **Tokens seen:** T2 logged cumulatively (20,597,763 attended / 6,809,535 output at step 207; step 25: 2,520,312 / 826,679). T4: `num_attended_tokens_seen` NOT logged; the figure above is the sum of own reply tokens from per-sample logs of one of two optimizer steps per update (prompt tokens not included).
4. **Checkpoint hashes for T2 and T4 are upload-time, not training-time:** the sha256 of T2/T4 checkpoints come from the HF LFS oid / MANIFEST computed by the uploader from the Volume file (and, for T2 207, T4 160 and T4 200, from a re-stream of the Volume file after the run). This re-hash (section 9) confirms the public step-120 file equals the recorded hash; it does not add an independent training-time hash.
5. **The resume.** The run is not one uninterrupted trajectory (section 5); u51-56 of attempt 1 were discarded; the vLLM log of attempt 1-3 was overwritten (the Volume vllm.log holds only attempt 4); `p1_games.jsonl` holds 560 duplicate rows from the resume append (deduped for all statistics).
6. **Selection effects:** the T2 step-25 parent was picked using the transfer score (5 candidates, one seed each); the update-60 checkpoint was picked after seeing the whole self-play curve and its collapse after about update 62 (T4 u50, u60, u80, u100 were evaluated; u60 was chosen by the author's decision, not by a rule fixed beforehand).
7. **Dataset not in git.** The SFT set is in the public HF dataset repo `CKL/agent-armageddon-teacher-v1` (21 MB file, too large for git); the raw teacher game logs (169 MB) are not published and API sampling is not deterministic, so regeneration gives a different set (needs the Mistral API and about 17 USD). The transfer items used for the evaluation are private by design.
8. **Evaluation stack difference:** training on Modal H100, evaluation numbers on gpuhost RTX 3090; the offset is not constant (section "Verification" of `crater-live/results/final_table.md`). The fresh-map 3-seed eval (the eval_command) was run afterwards: submitted model 0.2135, 0.2135, 0.1510 (mean 0.1927), base 0.000 on all three seeds, files in `competition/eval_results/fresh_seeds/`; it is a different map set from the 240 fixed maps above.
9. **Cost per stage** for T4 is an estimate (section 8), not a metered figure.
10. T2 final was trained to step 207 only to be a comparison model; the submitted chain uses nothing from steps 26..207.
