# halo-image/ : everything the Agent Armageddon (internal name: crater) runs mount over the stock Halo image (kept INSIDE crater/ so a fresh clone is enough)
- Base image: `public.ecr.aws/whitecircle/halo:blackwell-1.3.0rc1` (training, config resolver, stats); rollout server `halo:sglang-0.5.22-1.3.0rc1` (`--enable-lora`). Record the image digest with `docker images --digests` before a paid run (not recorded yet).
- `registry.py` : registers the `crater` environment in Halo's registry (mounted over halo/environments/registry.py).
- `adapter_sync.py` : adapter-only weight sync for LoRA runs (mounted over halo/trainers/grpo/rollout/adapter_sync.py). Needs env `CRATER_SKIP_BASE_PUSH=1` (poc/micro.py SHIM). Without the shim the run dies at step 1 with NCCL "Multiple ranks are using the same GPU" (seen in the stage-6 kill test).
- diagnostic variants (dump / subset8) were removed from this repo.
- `patches/reward_shuffle.patch` + `apply_patches.sh` : the halo-private change for reward_mode `shuffle` (3d placebo): new `reward_shuffle.py` + hook in `reasoning.py`. `apply_patches.sh` is idempotent, REFUSES if the image's reasoning.py is not base sha 13f6de5c9c63 or the patch does not apply, and writes `patches/{reasoning.py,reward_shuffle.py}` (+ `patches/MARKER`) which poc/preview.py mounts. Without it `reward_mode: shuffle` is unknown/no-op.
- The stats steps (poc/shuffle_stats.py, poc/skel_logs.py) run inside the Halo image because the host python has no pandas/pyarrow.
- THIRD-PARTY: `adapter_sync.py`, `patches/reasoning.py` and the reasoning.py hunk are Halo code (derived from the Halo image/halo-private): licence unchecked, **check before public**.

## Resume (kill-and-resume, skeleton stage 6)
`--resume_from_checkpoint=<ckpt>` works: global step, data order (prompt sets identical to the uninterrupted run), LoRA adapter (224 tensors) and the AdamW state (per-param step counter + exp_avg/exp_avg_sq norms continue; proven from optimizer.pt of ckpt-2 vs ckpt-4, results/micro/skeleton/s6b_resume_proof.json) are restored.
NOT resumed: the SGLang rollout server (must be restarted by the caller, ~72 s startup per resume) and the `async/total_rollouts` / generation-token counters (restart at 0 per segment: ledgers must SUM segments). Steps after the last checkpoint are recomputed (save_steps trade-off).

## GPUs
Multi-GPU (config gpus.count > 1) is wired only to `docker --gpus device=0..N-1` and is UNTESTED. Plan for Modal: one GPU per arm. Also: warm-start (stage 2w) is rebuilt inside the run from the PUBLIC base by the recorded recipe (config warm_start); `merged-qwen3-0.6b-sft2` is kept only for the 0.6B pilot rows, labelled "pilot, start checkpoint not rebuildable from recorded steps".
