# Deploying the Agent Armageddon (internal name: crater) play Space

## Deploy (from this repo)
The Spaces are deployments of `crater-live/hf_spaces/play` and `crater-live/hf_spaces/report`; see `crater-live/hf_spaces/README.md` and
`crater-live/tools/space_sync.sh` (DRY_RUN by default; `CRATER_SYNC_LIVE=1` uploads). By hand:
```bash
hf auth login                                   # token with write access
hf repos create <user>/agent-armageddon-play --type space --space-sdk gradio --flavor zero-a10g --public
hf upload <user>/agent-armageddon-play crater-live/hf_spaces/play . --repo-type space \
   --exclude '__pycache__/*' --exclude '*.pyc' --exclude '.pytest_cache/*'
hf repos create <user>/agent-armageddon-report --type space --space-sdk static --public
hf upload <user>/agent-armageddon-report crater-live/hf_spaces/report . --repo-type space
```
The ZeroGPU hardware is chosen by `--flavor zero-a10g` (or in Settings); not in the YAML. Free accounts may host 2 ZeroGPU Spaces.
Replace `WRITEUP_LINK_PLACEHOLDER` in `README.md` and `app.py` with the writeup link before the final deploy.
Note: `crater_engine/` in this folder is a copy of `crater-live/crater` + `crater-live/crater15` kept on purpose so the Space is self-contained.

## What was verified (CPU, fake model) and what was not
Verified: engine copy (scrubbed branch publish-prep-ft-hf, `crater_engine/crater` + `crater15`, 8 map types, parser, P1 prompt + base wrapper SEP), full fake game, replay
determinism, rendering, `import app`, local launch + Playwright click (one Fire click gives round 2). Config of the real checkpoint fetched (public): `Mistral3ForConditionalGeneration`,
bf16, 7.7 GB safetensors, tokenizer.json inside the folder; a TINY random model of that class built from the real config generated text from a 1689-token P1 prompt with exactly one BOS,
so the class and the text-only `generate` path work under transformers 5.24.1 (the version that exported the checkpoint). NOT verified: loading the 7.7 GB weights, anything on ZeroGPU.

## Uncertainties (read before deploy)
1. **Weights not loaded anywhere here.** First Space build downloads 7.7 GB. VRAM estimate: weights 7.7 GB + KV for ~2.4k tokens (26 layers, 8 KV heads x 128, bf16: ~0.25 GB) = about 8.5 GB, fits the 48 GB `large` slice easily. Cold start (disk -> VRAM stream) a few to ~20 s after the pack step; unmeasured.
2. **Version pins.** torch 2.9.1 and python 3.12 are on the ZeroGPU supported list (docs page); transformers 5.24.1 is only the exporter's version, its wheels need torch>=2.4 (not checked against ZeroGPU's torch build); if the build fails try transformers 5.27.1 or a 4.57.x. gradio 5.50.0 via `sdk_version` (ZeroGPU: Gradio 4+). `spaces` is preinstalled.
3. **`.to("cuda")` on Mistral3** through the ZeroGPU patch is untested. The loader uses `from_pretrained(dtype=bfloat16).to("cuda")` (no device_map). Top-level config has `use_cache: false`; `generate` passes `use_cache=True` explicitly.
4. **Reply length cap.** Harness cap is 4096 tokens; here `CRATER_MAX_NEW_TOKENS` defaults to 1500 (p95 of the submitted model's replies in results/keep_replies is 1333 tokens, median 888, 2.6% above 1500) with `duration=75`; Friendly mode (default) turns a cut/unparsable reply into a skipped round. A reply longer than that is "cut off" = invalid = match ends (same rule as the harness, but more often than at 4096). Base model averages 2498 tokens per call; no number for step-0120 is stored locally. MEASURE the reply length on the first real calls; raise the cap and `duration` (generation speed of HF `generate` on a 3B model ~30-60 tok/s guess, so 700 tokens ~ 12-25 s) if cuts show up.
5. **Quota.** visitor ~5 min/day GPU: a match of up to 25 rounds needs minutes, so most visitors cannot finish a long match; consider lowering the cap (flow/maps `CAP`) for the public Space. ZeroGPU compares the requested `duration` (60 s) with the remaining quota.
6. **Sampling** T=0.6, top-p 0.95 as the harness; seeds differ per match (nonce), so it is not reproducible against the eval numbers. Seat A (human) vs B (model) by choice; the eval harness seats by parity.
7. **Sessions** are plain dicts in `gr.State` and replayed per call (survives the GPU worker hop). `demo.queue(max_size=20)`.
8. Public-play maps use seed range 61,000,000 + 100,000*type + k (not training/self-play/eval ranges), start-validity rule as the pipeline.
9. GPQA/transfer items: none are in this folder (engine only). "Watch the model play the bot" toggle was not built.
10. A CPU test venv (gradio 5.50, transformers 5.24.1, CPU torch 2.9.1). Tests: `cd crater-live/hf_spaces/play && python -m pytest -q tests` (8 pass).
