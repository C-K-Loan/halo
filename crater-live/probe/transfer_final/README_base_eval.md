# Eval 1,275-item set and the base-model harness

## OPEN CONFLICTS (top of file on purpose)
1. Temperature: decisions log says 0.7, `run_final.py` and the card note say 0.6. (the author reading of "copy SPIRAL"): temperature 0.6, top_p 0.95 for BOTH benchmarks. Both are parameters (`--temperature`, `--top-p`), defaults 0.6 / 0.95; the author sees it before the transfer run.
2. `run_final.py` header and `README.md` still say "about 1,000 items, Part C of 250 own items". That older plan is NOT the 1,275 set; items_C.jsonl here is the near-transfer set. README.md and run_final.py are untouched (backup rule).
3. Reasoning Gym configuration: "easy configuration" was never published. Library defaults are used, except `rotten_oranges` n 5 to 12, `sokoban` 5 to 7 wide/high, 1 to 3 boxes, depth 30, `rush_hour` 1 to 15 moves (`build_C.TASKS`). Change one dict and rebuild if the author wants other levels.
4. transformers 5.27.0 (results/ministral3_base/requirements-pinned.txt) cannot be installed next to any vLLM up to 0.35.0 (they cap transformers below 5.26; 0.32.0 below 5.20). The vLLM venv records the resolver's version; with the Mistral flags transformers is not used for tokenizer or config.
5. Game sampling top_p: the old games used 1.0 (teacher run: not sent); says 0.95 for evaluation. Default 0.95 in `base_selfplay_eval.py`.

## What was built
| file | what |
|---|---|
| items_C.jsonl (local only, in PRIVATE_FILES) | 550 items: Reasoning Gym 250, SpatialEval-text 125, ACPBench 125, MATH-500 top-up 50. Same schema as items_A/B plus part "C" |
| ids_C.json, sources_C.json | public ids; pinned sources (commit + sha256), licence |
| adjust_1275.json | GSM8K 150 to 125: the 25 ids to drop from items_A (seeded). items_A and items_B are NOT edited |
| build_C.py | deterministic builder (seed 20261206, Reasoning Gym dataset seed 20261206 + task index; dedup on prompt; degenerate puzzles dropped) |
| nearcheck.py | graders: `rg_score` (task verifier, only 1.0 counts; boxed content only), `mcq_boxed` (SpatialEval, ACPBench) |
| manifest_1275.json (make_manifest.py) | counts per dataset and tier, sha256 per file, licence note, expected generations |
| run_base_eval.py | base harness (raw /v1/completions), run / grade / report |
| test_near.py, test_base_eval.py | 14 + 3 tests (grader gold/wrong/hand-made, regeneration, fake-server harness incl. resume, settings guard, STOP file) |

## Counts (manifest_1275.json): 1,275 items, 1,765 generations per model = card 29 exactly
Maths 445 items / 935 gens (MATH-500 250, GSM8K 125, AMC23 40 x8, AIME24 30 x8); General 80 (MMLU-Pro); Physics 250 (PHYSICS 128, JEEBench 50, OlympiadBench 41, IPhO 31); Near transfer 500 (Reasoning Gym 250, SpatialEval 125, ACPBench 125). Built subset items_A + items_B as stored = 750 items / 1,240 gens (`--set 750`).
Differences from card 29: none in counts. MATH-500: level 1 has only 43 items (40 used in A), so "250" is not 50 per level; the 50 extra come from the remaining 300 in proportion (L2 8, L3 11, L4 15, L5 16, L1 0).

## Sources and licences
- Reasoning Gym 0.1.25 (PyPI, Apache-2.0): procedural; 8 tasks (31 each, 32 for game_of_life and game_of_life_halting). Grader = the library's `score_answer`, only a score of exactly 1.0 counts. PROBLEM FOUND: the library's `game_of_life_halting` verifier is `bool(answer) == bool(gold string)`, which accepts ANY non-empty answer; we compare True/False ourselves. Rush Hour has no stored gold (None): a BFS solution is stored for the self-score test. `rotate_matrix` etc. need exact text match; the box content gets only formatting clean-up (`\text{}`, `\\` row breaks, `$`).
- SpatialEval text (`tqa`, MilaWang/SpatialEval @ 59ce0450): NO licence declared on card or code repo. Ids only for any public build; plaintext local. Spatial-Real left out (as in the note). Substitute if the author wants a licensed source: none needed for scoring; for a public release replace by generating Maze-Nav and Spatial-Grid with the authors' generator (not checked).
- ACPBench (ibm-research/acp_bench @ 05e5883d, CDLA-Permissive-2.0): MCQ test split, applicability 63 + progression 62 of 130 + 130 (seeded). Notes: chance 25 percent.
- MATH-500 (MIT parent set), GSM8K (MIT), AMC23/AIME24 (no licence declared), MMLU-Pro (MIT), PHYSICS (MIT), OlympiadBench (Apache-2.0), JEEBench and IPhO see licence_report.md.
- Class balance: game_of_life_halting True/False is not balanced by construction (chance level for that task is the majority share); report per task via the stratum field.
- GPQA items are not in any of these files and are never pushed (gpuhost_setup.sh pushes only mathcheck.py and scorer.py from transfer_v3).

## Harness (run_base_eval.py), no run done
Prompt text = `base_wrapper.build_prompt_text(item prompt)` = prompt + "\n\nReply:\n", no stop strings, EOS ends the reply (finish_reason stop), cap = item max_tokens 4096 (`--max-tokens`), top_p 0.95, per-item seed (20261206 + crc32(id)) % 2**31, n = k (8 for AMC23/AIME24). Raw replies appended + fsync BEFORE grading (`raw_replies.jsonl`); resume by rerunning (done ids skipped; changed settings on the same out dir refused); SIGTERM or `OUT/STOP` = no new request, exit 0; `--concurrency`; `--set 1275|750`; `--limit N` evenly spaced smoke subset. Report (report.json, report.md): per dataset, per tier (pooled items and macro over datasets), the A+B and C subsets separately, ALL; 95 percent bootstrap CI (2,000 resamples over items, as scorer.boot), generations, share cut at cap, share without a parsable boxed answer, mean tokens, tokens/s and wall seconds summed over sessions, completeness vs expected generations. Cut replies are scored on their text as in run_final (a box before the cut still counts).
Grading the Reasoning Gym items needs `reasoning-gym==0.1.25` in the client venv; without it `grade` stops with a message and the raw replies are safe.

Commands (client venv, from anywhere): `python3 -I probe/transfer_final/run_base_eval.py run --url http://HOST:8000 --model NAME --out DIR --set 1275`, then `grade`, `report` (run does both at the end).
Tests: `VENV/bin/python -I probe/transfer_final/test_near.py` and `test_base_eval.py`.
