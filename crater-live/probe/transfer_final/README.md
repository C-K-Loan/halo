# transfer-final (Parts A, B and C)

About 1,000 items, split: 50% shared benchmarks (A, 500) / 25% most-similar external physics (B, 250) / 25% our own items (C, 250). The 100-item transfer-v3 stays the quick smoke probe.

- A (items_A.jsonl): MATH-500 200 (40 per level), GSM8K 150, MMLU-Pro 80 (STEM-leaning: math 14, physics 14, chemistry/engineering/computer science/biology 13), AMC23 40 (all), AIME24 30 (all). GPQA-Diamond left out (pending the author). Part A doubles as the forgetting check (`run_final.py compare` flags a drop whose whole CI is below 0).
- B (items_B.jsonl): JEEBench physics 50, PHYSICS 128, OlympiadBench physics 41, IPhO 31; numeric or multiple choice only. See licence_report.md.
- IPhO provenance: taken from Sim2Reason's released file (HF asatpath/Sim2Reason-Data), no licence declared. IPhO and JEEBench ship as ids + loader (never plaintext in the public repo); PHYSICS and OlympiadBench may ship plaintext; PRIVATE_FILES stays as is until the author decides.
- Part B is reported THREE ways: per source, MICRO (all 250 items equal) and MACRO (mean of the four source scores; each source weighs the same). MACRO is the headline for Part B, in `report` and in `compare`. Sampling stays proportional to pool size.
- Caps: max_tokens 4096 for 4B; for 0.6B the floors run measures truncation and token use at 2048 vs 4096 (`run_final.py floors --caps 2048 4096`: per-cap table with truncation rate and token histogram), then ONE cap per model size is fixed and written to results/caps.json; `run --max-tokens N`. avg@8 (k=8) for AMC23/AIME24.
- Audit (free, not run until the floors run exists): `audit_b.py sample` lists 30 random correct Part B items (id, gold, reply tail) for a hand/agent check of wrong-unit / wrong-quantity answers the leading-number rule let through, with a verdict template; `audit_b.py score` gives the false-accept rate with a Wilson CI.
- Seeds: random.Random(f"20261206-<source>[-<stratum>]"); sources pinned by repo@commit + sha256 in sources.json (parts' own files sources_A.json, sources_B.json).
- Public/private: PRIVATE_FILES lists the plaintext items and cache/ (stripped from the public build). Public: ids_A.json, ids_B.json, sources*.json, load_items.py (`python load_items.py A|B` rebuilds items from the pinned sources and fails on any id or sha mismatch), scorers, tests.
- Scoring: SPIRAL boxed-answer rule (only \\boxed{} counts), prompts as SPIRAL; maths via ../transfer_v3/mathcheck.py, physics via physcheck.py (numeric with tolerance, multi-letter choice sets). Deviations: temperature 0.6 / top-p 0.95 as SPIRAL, thinking off, max_tokens 4096 (PROPOSAL; SPIRAL does not state it), avg@8 (k=8) for AMC23/AIME24 and pass@1 elsewhere (SPIRAL: avg@32).
- Stats: per part, per source and per answer type, bootstrap 95% CIs (scorer.boot, seed 20261203); paired change between checkpoints over shared items.
- Floors: `run_final.py floors --models <base 0.6B> <base 4B>` runs one base-model pass per size and writes a table that REPORTS every source with a read ('AT FLOOR', 'AT CEILING', 'readable'), never drops one. Wall time per checkpoint at both sizes is 'not measured' until it is run.
- Tests: `python3 -m unittest probe/transfer_final/test_transfer_final.py` (counts, ids file, gold-answer self-score for all 750 items, known-answer forms per source family, tolerance edges, MCQ sets, scientific notation, forgetting flag).
- Build: needs pyarrow (`build_A.py`, `build_B.py`); the other scripts are stdlib only.

## Part B per source (pool, excluded by type, sampled)

| source | items in file | excluded (by type) | eligible pool | sampled | sampled by type |
|---|---|---|---|---|---|
| JEEBench-physics | 123 | none | 123 | 50 | mcq-multi 21, numeric 18, mcq 11 |
| PHYSICS-en | 1000 | multi-part 364, numerical but symbolic 31, expression 233, equation 40, open-end 11, t/f 5, mcq unparsable 1, interval 2 | 313 | 128 | numeric 107, mcq 21 |
| OlympiadBench-physics | 236 | numerical but symbolic/unparsed 3, expression 114, equation 3, multiple-answer flag 9, multi-part 3, expression,numerical 1, numerical,expression 1, equation,numerical 1 | 101 | 41 | numeric 41 |
| IPhO | 77 | none | 77 | 31 | numeric 31 |
