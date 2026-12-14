# Base model provenance read-only, 2026-12-12)

Model: `mistralai/Ministral-3-3B-Base-2512`, dir on gpuhost `~/crater-eval/weights/ministral3-3b-base` (downloaded by `gpuhost_setup.sh` with `hf download --revision`, local-dir, so no `snapshots/<hash>` folder; the hash is in `.cache/huggingface/download/*.metadata`, line 1).

- Commit hash (line 1 of all 11 `.metadata` files incl. consolidated.safetensors, config.json, params.json, tekken.json): `6f9c4b12a95b139af68670a6713616b757923735`
- Pinned in `tools/rented_eval.sh` MODEL_REV, `results/crater15_base_eval/gpuhost_setup.sh` MODEL_REV and `results/crater15_base_eval/manifest_versions.json` (E0 base eval manifest): same hash.
- Current hub head (public API `https://huggingface.co/api/models/mistralai/Ministral-3-3B-Base-2512`, read 2026-12-12, lastModified 2026-01-15T11:17:21Z): `6f9c4b12a95b139af68670a6713616b757923735`. MATCH.

sha256 computed on gpuhost now (consolidated.safetensors equals the LFS etag in its .metadata and the E0 manifest):
| file | sha256 |
|---|---|
| consolidated.safetensors (7,698,234,952 B) | ef360c7ab1c4d3f4d4c426f6038dc2979e7e7ef4d5f016c6b23bd435f94202f8 |
| config.json | c89d1a0b4f237d2892ce911d1fe03e9e5a4834579f7149ebc715a4c3fa564214 |
| params.json | d15587c57574d2a92c66ff2552c6db5173d4c440ad47f7454dc51bad0ecaeb59 |
| tekken.json | e29d19ea32eb7e26e6c0572d57cb7f9eca0f4420e0e0fe6ae1cf3be94da1c0d6 |
| tokenizer.json | 577575622324b2e099e2648be26bdeb5e5815ffe66d7004e9e3ddbf421db6bf1 |
| tokenizer_config.json | f3a437d1214f6b61c8eae19d1256b0ebbf567793f6dcc1f63f4a30b829f85235 |
| generation_config.json | e0923390059f84a9180b00e5501778acc45ea9856cd7f2fd68208b360927c677 |
| special_tokens_map.json | 486a0ad6c426d698f63d5332a78923f0529789f6f0a32fbc86433cd7dcc14693 |
| processor_config.json | ece2373c2ae391bce18785a1810543bc6173a1f28b6767cffab2c35dbea5f002 |
| model.safetensors.index.json | 7829dcf0040e34f1172b401563fcbb27cc3c5a0244ef01e6af18b7a64d63a81e |

Caveats: the sharded `model-0000*` files are NOT on gpuhost (excluded; vLLM loads the Mistral-format consolidated file). That the E0 row was produced from exactly this directory is inferred from the E0 manifest (same revision and same sha256 for the four files it lists), not from a run log of the weights path.
