# Reproducing the Agent Armageddon (internal name: crater) models (Ministral 3 3B Base, SFT then self-play GRPO)

Everything here runs from the repo root of this branch (Halo v1.3.0 + our 12 overlay files at `halo/`, our code in `crater-live/`, recipes in `competition/recipes/`). Paths are relative to the repo root. `$HACKATHON_ROOT` is not needed: the launchers resolve the repo root relative to their own location (`HALO_DIR` overrides the Halo checkout; if there is no `halo-private/` next to `crater-live/`, the repo root is used).

## What is public and what is not

| item | status |
|---|---|
| code, recipes, configs, N1 filter, struck maps, both map manifests (teacher manifest is minified JSON, same content), transfer-eval CODE | in this branch |
| SFT training set `sft_n1_273.jsonl` (2180 rows, 21 MB) and its manifest | NOT in git (size). Public Hugging Face dataset repo `CKL/agent-armageddon-teacher-v1` (download the file from there). Put the file at `crater-live/results/crater15_dataset/sft_n1_273.jsonl` |
| raw teacher game logs (169 MB) | not published; API sampling is not deterministic, so regeneration gives a different set |
| model weights (stage 1 and 2) | Hugging Face Hub `CKL/agent-armageddon-t2-sft-ckpts` (folder `ckpt/step-0025`), `CKL/Ministral-3B-Armageddon-0.1` (folder `ckpt/step-0120`, the submitted model); each repo has `MANIFEST.json` with sha256 |
| transfer items (1275, GPQA-derived/licensed sources) and the maths-QA scoring items | PRIVATE by design, never published. The transfer and maths-QA numbers in the model card cannot be re-run by others. The CODE is in `crater-live/probe/transfer_final/` and `crater-live/probe/transfer_v3/`; put your own `items_A/B/C.jsonl` (format: `load_items.py`) next to it |
| checkpoints, optimizer states | not in git (Hub) |

Caveat: the original chain includes one crash and a resume (T4 crashed at update 112 and resumed from checkpoint-100; see `competition/submission_recipe.md`), so retraining is not bit-identical. The submitted checkpoint is public, so the evaluation is exactly reproducible; retraining only statistically.

## 0. Environment

Trainer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, rollout server image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (vLLM 0.32.0; see `crater-live/tools/modal_app.py` `TRAINER_IMAGE`, `VLLM_IMAGE`). Evaluation pins (uv, Python 3.12, vllm 0.32.0, mistral_common 1.13.1, tokenizers 0.23.3, reasoning-gym 0.1.25) are in `crater-live/tools/rented_eval.sh`. Outside Modal, overlay the env registry and apply the patch exactly as `modal_app.py` `build_image` does:

```bash
cp crater-live/halo-image/hopper-1.3.0/registry.py halo/environments/registry.py
patch -p1 --no-backup-if-mismatch < crater-live/halo-image/patches/pr469_engine_view.patch
export PYTHONPATH=$PWD:$PWD/crater-live HALO_DIR=$PWD
```

## 1. Base model

`mistralai/Ministral-3-3B-Base-2512` at revision `6f9c4b12a95b139af68670a6713616b757923735` (pinned as `model_revision` in `competition/recipes/T2_sft.yaml`).

## 2. Data (stage 1)

Training set: 2180 rows (N1-filtered winner replies of Mistral Small 4 playing itself, prompt P1 = `crater-live/crater15/templates/P1.txt`). Either download `sft_n1_273.jsonl` from `CKL/agent-armageddon-teacher-v1` to `crater-live/results/crater15_dataset/`, or regenerate (paid Mistral API, about 17 USD, not deterministic):

```bash
export MISTRAL_API_KEY=<key>
cd crater-live
python3 -m crater15.dataset_gen run --go --per-type <N> --hard-usd <X> --max-usd <Y> --concurrency 8   # N/X/Y: the original generation ran in waves (1, then 10 and 30 games per type); the per-wave values are not stored in one script, any setting that gives at least 50 decided games per map type is equivalent in kind;
python3 results/crater15_dataset_filter/extract.py        # rebuild moves_cache.json (replays the kept games; needs the raw logs in results/crater15_dataset/run/)
python3 -m crater15.export_n1 --mode sim                  # N1 filter + results/struck_maps.json -> sft_n1.jsonl
python3 -m crater15.cap_n1 --target 273                   # per-type cap -> sft_n1_273.jsonl
cd ..
```

`dataset_gen` needs the teacher manifest `results/crater15_dataset/manifest.json` (included). `extract.py` and `export_n1` also need `results/crater15_dataset_alt/audit/audit_common.py` (included) and the raw logs (not published).

## 3. SFT (1 GPU, 207-step run; keep checkpoint-25, steps 26..207 are not used)

```bash
bash crater-live/tools/train_stage.sh sft T2_sft competition/recipes/T2_sft.yaml <RUN_DIR_T2> - crater-live/results/crater15_dataset/sft_n1_273.jsonl
# -> <RUN_DIR_T2>/ckpt/checkpoint-25   (= CKL/agent-armageddon-t2-sft-ckpts@ckpt/step-0025, model.safetensors sha256 179aa5db...)
```

Seeds are hard-coded in `train_stage.sh` (20261212 / 20261213 / 20261214). Modal form used for the submitted run: `modal run crater-live/tools/modal_app.py::run_stage --stage T2_sft --run-id lineage1` (needs the Modal secret `hf-token`). The same recipes also exist as `crater-live/results/configs/T2_sft.yaml` and `T4_selfplay.yaml`.

## 4. Self-play GRPO (2 GPUs: trainer on GPU 0, vLLM rollout server on GPU 1)

100 updates planned; the SUBMITTED model is update 60 = optimizer step 120 = checkpoint-120 (weights are saved every 20 steps).

```bash
PARENT_CKPT=<RUN_DIR_T2>/ckpt/checkpoint-25 CUDA_VISIBLE_DEVICES=0,1 VLLM_CMD="vllm serve" \
  bash crater-live/tools/train_stage.sh rl T4_selfplay competition/recipes/T4_selfplay.yaml <RUN_DIR_T4> <RUN_DIR_T2>
# -> <RUN_DIR_T4>/ckpt/checkpoint-120   (= CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120, model.safetensors sha256 e6d2cd6f...)
```

Modal form: `modal run crater-live/tools/modal_app.py::run_stage --stage T4_selfplay --run-id lineage1`. Not yet run by us outside Modal on a plain 2-GPU box: the `train_stage.sh` path is stored and tested only with stubs.

## 5. Evaluation against bot:naive:12 on fresh maps (1 GPU, 3 seeds)

```bash
for s in 1 2 3; do
  python3 crater-live/tools/eval_fresh.py --model base --seed $s
  python3 crater-live/tools/eval_fresh.py --model CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120 --seed $s
done
```

Ruleset p1 is chosen automatically for the `CKL/agent-armageddon-t4-*` and `CKL/agent-armageddon-t2-sft-*` repos (the old `CKL/crater-*` ids redirect) (`--ruleset` to override). `--fake` runs the whole path without a model or GPU; `--manifest-only` only draws the maps; with a running completions server use `--url <url>`. The map draw skips terrain that is in the two included manifests, so seed 1 draws the same 96 maps as ours.

Expected numbers (ours, one RTX 3090, vLLM 0.32.0; per-seed files in `competition/eval_results/fresh_seeds/`): submitted model 0.2135, 0.2135, 0.1510 on seeds 1, 2, 3 (mean 0.1927, 96 games per seed), base 0.000 on all three. Sampling is not bit-identical across GPU types and vLLM builds, so expect differences of a few hundredths per seed. Different map set, stored: 240 fixed maps, sampling seed 0: T4 u60 0.1667 [0.127, 0.210], base 0.0042 (`competition/model_card_T4u60.md`).

## 6. 240-fixed-map evaluation behind the model card

Needs `crater-live/results/crater15_eval/manifest.json` (included; rebuildable only with `python3 -m crater15.eval_maps build`, which needs the teacher manifest). Code: `crater-live/tools/game_score/`, `crater-live/tools/rented_eval.sh`, `crater-live/tools/curve_eval.py`.

The stored 240-game runs were produced by the stages of `crater-live/tools/rented_eval.sh` (`serve`, then `game_score_bot`; stage list in `rented_eval.sh --help`; queue stages `*_game_score_*` in `crater-live/results/configs/lineage_queue_eval_modal.yaml`). The exact command line of each stored run was not saved in one place and was not re-run for this document; for a one-command reproduction of the submitted model use section 5 (fresh maps).

## 7. Transfer and maths QA

Private items, not reproducible publicly (see the table above). On your own items: place `items_A/B/C.jsonl` in `crater-live/probe/transfer_final/` and run `python3 crater-live/probe/transfer_final/run_base_eval.py` (see `README_base_eval.md` there; it is also the `transfer` stage of `rented_eval.sh`). Maths QA: `crater-live/tools/crater_qa_eval.py` (items not included).

## Hugging Face Spaces
The play Space (`CKL/agent-armageddon-play`, Gradio on ZeroGPU) and the report Space (`CKL/agent-armageddon-report`, static) are deployed from `crater-live/hf_spaces/play` and `crater-live/hf_spaces/report` with `crater-live/tools/space_sync.sh`; see `crater-live/hf_spaces/README.md`.

## Tests (CPU, no GPU, no API)

`python3 crater-live/tools/test_eval_fresh.py`, `python3 crater-live/tools/test_scrub_for_public.py`, `python3 crater-live/tests/test_prompt_lock.py`, `python3 crater-live/tests/test_parse_tolerant.py`; `PYTHONPATH=$PWD:$PWD/crater-live python3 crater-live/tests/test_crater_p1.py` needs the `halo` package.
