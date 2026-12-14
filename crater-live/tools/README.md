# crater-live/tools: scripts used by the reproduction

CPU tests: `python3 <tool>/test_<name>.py` (stdlib; stubs instead of Modal, vLLM and the Hub).

| script | used for (see `crater-live/REPRODUCE.md`) |
|---|---|
| `train_stage.sh` | SFT and self-play GRPO stages (recipes in `competition/recipes/`) |
| `modal_app.py` | the same stages on Modal (`run_stage`), image build, upload of checkpoints |
| `eval_fresh.py` | evaluation against `bot:naive:12` on freshly drawn maps (`--fake` runs without a model) |
| `rented_eval.sh`, `rented_eval_helper.py` | evaluation on a rented GPU machine (`--help` lists the stages) |
| `game_score/` | the 240-fixed-map game scorer (model vs bot) |
| `curve_eval.py` | evaluation of intermediate checkpoints |
| `crater_qa_eval.py`, `math_qa*.py` | maths-QA transfer evaluation (items not published) |
| `queue_runner.py`, `minilineage.py`, `modal_session.py`, `release_stage.py` | stage queues in `results/configs/lineage_queue_*.yaml` |
| `hf_upload.py`, `copy_off.py`, `provenance*.py` | checkpoint upload and provenance records |
| `space_sync.sh` | deploys `hf_spaces/play` and `hf_spaces/report` to the two Spaces |
| `scrub_for_public.py` | publication scrub (private items, paths, hosts) |
| `profiling/` | per-stage timing and GPU sampling used by `train_stage.sh` |
