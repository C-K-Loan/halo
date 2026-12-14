# Provenance recovered after the run for T2_sft and T4_selfplay_f1

ALL values below were RECOVERED AFTER THE RUN (2026-12-13) from local files and logs. They were NOT captured at run time: log_audit FAILed "halo git sha" (halo not a git repo in the container) and "pip freeze vLLM" (T4) in the original provenance. Treat as strong circumstantial evidence, not run-time capture.

## 1. Halo code (git sha)

| item | value | source | status |
|---|---|---|---|
| Halo base | tag `v1.3.0`; trainer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (stock code at /workspace) | tools/modal_app.py TRAINER_IMAGE, halo-private `git describe` = v1.3.0-102-g1277b485 | recovered after |
| Halo overlay files (our edits mounted over the image, list `OVERLAYS` in tools/modal_app.py) | last commit touching `halo/` in halo-private: `3a121652` (2026-12-12 05:08 +0100, "Crater lineage patches: moves_per_update, rolling full state, per-sample logging") | `git log -- halo` in ~/Agent/career/workspace/halo-private; `git diff --stat` of the overlay paths between the run-time HEADs and current HEAD is EMPTY; working tree has no modified tracked files (only .bak untracked) | recovered after |
| halo-private HEAD at T2 start (2026-12-12 09:18 +0100) | `3c49c3e4aeb47f90ba49ac6033b9cd0ea2b2f74f` | git log --before | recovered after |
| HEAD at T4 attempt 1 start (16:10Z = 17:10 +0100) | `53d81376223144cad78cc7a22978033ad5a347b9` | git log --before | recovered after |
| HEAD at T4 attempt 4 (resume after wrap fix, 21:32Z = 22:32 +0100) | `589e13032e04f935ee9c778983d822577e900f0c` | git log --before | recovered after |
| Agent Armageddon (internal name: crater) code | tree sha256 T2 `6409c1e2...a1ab` (385 files); T4 attempt 1 `fe1a586b...8e3e` (394 files), attempts 2-3 `7a897a4a...d7c7`, attempt 4 `823c7995...3517`; tar snapshots in provenance/snapshot/<ts>/ on the Volume | Volume W/stages/<stage>/provenance/run_provenance*.json | captured at run time (not part of the gap) |

Caveat: whether the overlay files in the built image equal the commit exactly is inferred (no change to the overlay files after 3a121652, in any later commit); the image itself was not opened.

## 2. vLLM

| item | T4_selfplay_f1 | T2_sft |
|---|---|---|
| vLLM version | **0.32.0** | not used (SFT, no rollout server; log_audit NA) |
| source | W/stages/T4_selfplay_f1/vllm.log line 3 ("version 0.32.0") and line 14 ("Initializing a V1 LLM engine (v0.32.0)") 2026-12-12 21:33-21:34Z; the log holds ONE start = attempt 4 only (earlier attempts' vllm.log was overwritten) | n/a |
| image tag the venv is copied from | `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (tools/modal_app.py VLLM_IMAGE, copied to /opt/vllm-env) | n/a |
| full vLLM pip freeze | NOT recoverable locally (provenance/pip_freeze_vllm.txt was never written; python_vllm was recorded as /bin/bash). Needs: run `/opt/vllm-env/bin/python -m pip freeze` inside the pinned image, i.e. `docker run --rm <digest> pip freeze` on a machine that can pull it (about 20 GB, free but slow), or a Modal CPU function (billed, NOT run). | n/a |

## 3. Image digests

Registry digests read now from public ECR with an anonymous manifest HEAD (free, read-only; the tag may have moved since the run, so these are "tag digest at 2026-12-13", not proven identical to the run):
- `public.ecr.aws/whitecircle/halo:hopper-1.3.0` -> `sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`
- `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` -> `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`

Modal image ids that were actually used (captured at run time in run_provenance*.json hardware.env.MODAL_IMAGE_ID; these are Modal-side ids, not registry digests):
- T2_sft: `im-3jnG0F13EJiWicw68LMwGn`
- T4_selfplay_f1 attempt 1: `im-4UlGNu1k6RrVtoBwFOkrEi`; attempts 2-3: `im-0N1wZ2L2jF5OqbzwUuiG48`; attempt 4 (final 100->200): `im-Kazp0kzZYPHyAQgW51JUFL`
The registry digest that Modal resolved when it built each image is only visible through the Modal image object (modal image/app inspection needs no GPU function but was not attempted); halo-image/README.md says the digest was never recorded.

## 4. Trainer pip freeze (captured at run time, identical T2 and T4: 394 packages)
torch 2.11.0+cu130, transformers 5.24.1, trl 1.14.2, peft 0.22.0, accelerate 1.11.0, ray 2.58.0, safetensors 0.8.0, tokenizers 0.23.1, liger_kernel 0.8.4, numpy 2.4.6; NCCL 2.31.2 (stage.log). Source: provenance/pip_freeze_trainer.txt + env.json on each stage dir. The T4 provenance also pip-freezes no vllm/halo package in the trainer env.
Base model: mistralai/Ministral-3-3B-Base-2512 @ 6f9c4b12a95b139af68670a6713616b757923735 (T2); T4 parent = T2_sft checkpoint-25.

## 5. Tokens seen and checkpoint hashes (see also)
- T2: attended and unmasked-output tokens seen are logged cumulatively -> results/t2_tokens_seen.csv (final 20,597,763 attended / 6,809,535 output).
- T4: `num_attended_tokens_seen` NOT logged; derived own reply-token sums from persample (one of two optimizer steps per update) -> results/t4_tokens_seen.csv.
- Checkpoint sha256 for all 9 T2 and 10 T4 checkpoints -> competition/eval_results/checkpoint_sha256_T2_T4.csv. 18 from the HF LFS oid of the public repos (CKL/agent-armageddon-t2-sft-ckpts, CKL/agent-armageddon-t4-selfplay-ckpts, anonymous API, zero transfer; also equal the repo MANIFEST.json sha256). T2 step 207 and T4 step 160 were re-hashed by streaming the file from the Volume (`modal volume get ... -`, first 7,698,241,104 bytes through sha256sum, nothing written to disk): both MATCH the HF oid. T4 step 200 (final) is not on the public repo, so its hash was computed the same way. These hashes were obtained after the run, not at run time.

## Closest recorded package list (added 12-13,)
The full vLLM/training pip freeze was NOT captured for T2 or T4 at run time and no billed function was run to recover it. The closest recorded package list is the pip freeze of the T4c_hp stage (training 394 lines, vLLM 266 lines, on the Volume under W/stages/T4c_hp/provenance/ and the smoke stage W/stages/T4c_smoke_hp/provenance/). Caveat: T4c_hp uses the same base image family and the same Halo tag (v1.3.0) with a REBUILT overlay, built on 2026-12-13, so package versions could differ from the T2/T4 images (the T4 image digests are listed above; the vLLM version 0.32.0 is the only version confirmed from a T4 log, attempt 4). Treat this list as "closest recorded", not as the exact T2/T4 environment.
