# Public repo scope

Rule: the public repo holds only (a) what reproduces the submission (teacher data generation, SFT, self-play, evaluation vs bot, transfer-eval code, game engine, configs and recipes, eval results) and (b) what builds and deploys the public report and the two Spaces. Knowledge-base pages, the old site, dashboards, page builders, play servers of the old site, ops tooling, agent briefs and experiment leftovers are not here (they live on the private `work` branch and on the private branch `kb-archive`).

Base of this diff: Halo `6fe2d75d`. Parent of this commit on both publish branches: `publish-prep-ft-hf` d070f68e, `publish-prep-ft-mistral` deae504d. Both branches get the identical removal (the two track-specific lines in `competition/submission.yaml` and `competition/SUBMISSION.md` stay different).

## Removed

| group | files | reason |
|---|---|---|
| `crater/` (old top-level tree: engine copy, hedgewars, poc, report, runs-shots, results/shots, tests, briefs) | 78 | duplicate of `crater-live/crater` plus old-site and experiment leftovers; only `crater/probe/graders.py` and `run_probe.py` stay (the transfer code imports them) |
| `crater-live/runs/*` (crater2, v3, duels, haiku) | 119 | experiment match logs, not used by any recipe or test |
| `crater-live/runs-shots`, `runs-judge` | 103 | old shot-suite and judge results, experiment-only |
| `crater-live/poc/*` | 127 | proof-of-concept chains and probes (aim-SFT, logic probe, overnight chains), not imported by the reproduction path |
| `crater-live/perf/{deep,trace,share,sample,REPORT-*,bench_env*,ledger,figure_b,mine_logs,token_stats*,prices,...}` | 55 | perf experiments; kept: `perf/timed_env.py`, `perf/timing.py` (imported by the env registry) and their test |
| `crater-live/analysis`, `vibe_work`, `config/` (skeleton, training_files), `run_skeleton.sh` | 11 | scratch analysis and ablation planning |
| `crater-live/crater15/*_build.py` page builders (`main_page`, `overview`, `questions_page`, `radar_candidates`, `edge_cases`, `launch_sheet`, `maps_review*`, `review*`, `eval_maps_page`, `dataset_preview`, `dataset_replays_build`, `dataset_publish`, `dataset_record`, `record_llm_kind`, `alt_pages`, `base_eval_publish`, `wave1_record`, `wave1_review`, `maps_icons`) | 24 | KB, dashboard and review pages (write to the old site) |
| `crater-live/crater15/play_server.py`, `play_api.py`, `crater/serve.py`, `crater/report.py`, `crater/maps_*` builders | 6 | play server and pages of the old site (public play Space is `hf_spaces/play`) |
| `crater-live/tools`: launch sheet, projection, closing checklist, t2p/t4/t5 watchers and gpu evals, p2b/p3p4/locked reports, teacher reports, git-sync, profiling-free ops (`evening_chain`, `refresh_submission_pkg`, `teach_release`, `step_watchdog`, ...) and their tests | 51 | ops tooling and report builders; kept: everything REPRODUCE.md, the recipes' queue configs and kept tests import |
| `crater-live/tools/README.md` (34 KB launch log), `crater15/README.md`, `crater_q/README.md`, `ORDER_NOTES.md`, `TEACHER_GEN_NOTES.md`, `results/crater15_dataset/{DESIGN,NUMBERING}.md`, `tools/game_score/PLAN.md`, `crater/probe/SOURCES.md`, `probe/transfer_v3/{README,similarity_rubric}.md`, `probe/transfer_final/licence_report.md` | 11 | planning and process notes; `tools/README.md` replaced by a short table |
| `probe/transfer_v3/tag_v3.py`, `tag_agreement.py` | 2 | similarity tagging of the private set, needs the removed rubric |
| `halo-image/patched/online.{orig,subset}.py`, `adapter_sync_dump.py` | 3 | `.orig` and diagnostic variants, not applied by `apply_patches.sh` |
| tests of removed code (`test_gym`, `test_yesno`, `test_aimsft_kstart`, `test_teacher_*`, `test_projection`, ...) | 9 | target removed |

Total removed from the tree in this commit: see the commit stat (about 600 files). Edited: the closing-checklist stage removed from two queue configs, page-writing parts removed from `alt_dataset_gen`, `dataset_replace` and four tests, `queue_runner` projection hook removed, `test_minilineage`, `test_modal_session1`, `test_step_units` trimmed, `crater_p1/pins.json` regenerated (golden prompt hashes unchanged) and the two hash asserts in `tests/test_p2_env.py` updated (comment-only change of `crater_p1/core.py`, `halo_env.py`).

## Scrub of process text
Internal run numbers, agent and host names, private workspace paths (now `workspace`), knowledge-base paths and the author's name in prose were removed or neutralised in all of `crater-live/` and `competition/`. `CKL/agent-armageddon-*` and `CKL/crater-*` are Hugging Face repo ids and stay (the old `crater-*` ids redirect). `CITATION.cff`/`LICENSE` are Halo upstream and untouched.

## Kept (reproduction and report)
engine `crater-live/crater`, `crater15` (teacher generation, N1 filter, fresh maps, alt mode used by the scorer), `crater_p1*`, `crater_p2` (prompt lock), `crater_q` (registered env), `probe/transfer_final|transfer_v3` (code only), `halo-image`, `tools` (training, eval, Modal, queues, upload), `results/configs`, `results/crater15_*` manifests, `competition/` (submission.yaml, SUBMISSION.md, recipes, hf_cards, eval_results, model cards), `hf_spaces/play` and `hf_spaces/report` (index + radar, lineage, stalemate, transfer-sunburst pages only; no KB pages), CPU tests.

## Unsure (kept, for the author to decide)
- `tools/curve_charts_build.py`, `tools/build_trace_models.py`, `tools/condense_traces*.py`, `tools/minilineage.py` (+ tests): may be the builders of the charts and traces viewers of the public report; `build_trace_models.py` still has an optional `--pull` over ssh to a private host alias.
- `crater_q/`, `crater_q_build/` (incl. `wall_rebound_analysis.py`): question-stage code; `crater_q` is imported by the env registry, the build folder is experiment-leaning.
- `crater15/refill_n1.py`, `alt_*.py` (alternating-turn mode): `game_score` imports parts of it; the rest is an unused second mode.
- `crater/probe/graders.py`, `run_probe.py` outside `crater-live/` (needed by transfer code; path added to `run_base_eval.py`).
- `probe/transfer_v3/{fetch,gate,generate,sources.json}` and `probe/transfer_final/{sources*.json,ids_*.json,manifest_1275.json}`: code and ids for the private GPQA-derived sets; no item text, shingle scan clean, but the author should confirm ids/source lists may be public.
- `crater-live/tests/*` for removed experiments that still import kept engine code (`test_ablate15`, `test_probe_v2`, `test_transfer_v2`): fail or pass only with the private items or logs.
- `halo/` overlay files and `tests/cpu`, `scripts/benchmarks`: Halo-side changes, not touched.
- The word `vault` still appears in upstream Halo test names (`vaultgemma`), not ours.

## Checks run
- `ast` parse of all 299 python files in `crater-live/`, `crater/`, `competition/`: OK; `bash -n` on all `.sh`: OK.
- `hf_spaces/play` pytest: 9 passed. `test_eval_fresh`, `test_prompt_lock` (RESULT GREEN), `test_parse_tolerant`, `test_scrub_for_public`: pass. `eval_fresh.py --fake` end to end: OK; `--help` of dataset_gen, export_n1, cap_n1, curve_eval, run_base_eval, rented_eval.sh: OK.
- Shingle scan (8-word shingles of the private transfer items vs `crater-live/` and `competition/`): 0 hits. Secret scan: only item-name mentions.
- grep for the old site name, KB paths, vault names, home paths, host aliases, coordination ids and agent names: 0 hits outside upstream Halo.
- Size: whole tree 65 MB, largest file below 1 MB; changed files under 100 MB.
