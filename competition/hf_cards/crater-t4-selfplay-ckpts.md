---
license: apache-2.0
base_model: mistralai/Ministral-3-3B-Base-2512
tags: [halo, crater, white-circle-halo-competition, research-checkpoint]
---

# Agent Armageddon: Ministral-3B-Armageddon-0.1 released

<img src="https://huggingface.co/datasets/CKL/agent-armageddon-assets/resolve/main/header.png" alt="Agents Armageddon" width="100%">

**Interactive write-up and demo:** https://huggingface.co/spaces/CKL/agent-armageddon-report      
**Play against the model:** https://huggingface.co/spaces/CKL/agent-armageddon-play

**About this repo: SFT + self-play checkpoints (contains the submitted model)**

Checkpoints of the self-play GRPO run (100 updates, one update = 2 optimizer steps) that starts from the SFT model after 25 steps.      
The submitted model is the folder `ckpt/step-0120`: SFT 25 steps + self-play 60 updates ("SFT + self-play, 60 updates (submitted)").      
It scores 0.167 against the scripted bot (240 games; seed-0 eval; base 0.004, teacher 0.129), 0.193 on average over 3 fresh-map seeds, with 0.9% invalid answers and a transfer score of 0.321 against 0.368 for the base: no positive transfer.      
Later checkpoints (update 80 and 100) collapse into round-cap stalemates, see the chart; use `step-0120`.      
Base model `mistralai/Ministral-3-3B-Base-2512` (revision `6f9c4b12a95b139af68670a6713616b757923735`).      
Layout: `ckpt/step-NNNN/` folders (weights only; one update = 2 optimizer steps), `MANIFEST.json` with size and sha256 per file.      
Evaluate with `python3 crater-live/tools/eval_fresh.py --model CKL/agent-armageddon-t4-selfplay-ckpts@ckpt/step-NNNN --seed 1` from the code repository.      
Not tuned for general use.      
Apache 2.0.

**Team lead:** @C-K-Loan

Model: https://huggingface.co/CKL/Ministral-3B-Armageddon-0.1 (folder `ckpt/step-0120`). Trained with Halo for the WhiteCircle Halo competition.

**Training a 3B model to play on par with its 119B teacher at a Worms Armageddon style game (SFT + self-play GRPO) for 45$**

RLVR and SPIRAL-style self-play on games have reported transfer to reasoning benchmarks [[1]](https://arxiv.org/abs/2506.24119) [[2]](https://arxiv.org/abs/2610.13995) [[3]](https://arxiv.org/abs/2506.08011) [[5]](https://arxiv.org/abs/2604.17696) [[6]](https://arxiv.org/abs/2505.19914) [[7]](https://arxiv.org/abs/2604.11805).     
We ask if a physics game does the same.

We present **Ministral-3B-Armageddon-0.1**: Ministral 3 3B as base, trained via teacher SFT (Mistral Small 4, 119B) and SPIRAL-style self-play GRPO on a two-player artillery physics game with verifiable rewards, inspired by [Worms Armageddon](https://www.youtube.com/watch?v=05SbgPklysM).

While not transferring to any meaningful metric, the model's skill in the game is on par with the teacher:
its score against a scripted bot rises from 0.004 to 0.167 (teacher 0.129), its hit rate from 1.2% to 7.4%, and its invalid moves fall from 77% to 0.9%.
You can play against it on https://huggingface.co/spaces/CKL/agent-armageddon-play.

In our game, two worms on a destructible 2D map can walk, jump and shoot each turn.
Shots require a power and an angle and are affected by gravity and wind.
Both players' turns play out in parallel, to remove the first-player advantage.

**Method:** Two stages, 145 optimizer steps total:
1. Teacher SFT: We generate 2,180 turn samples with the teacher playing itself. We then train the student for 207 steps on the teacher's moves with batch size 32 and LR 1e-5. With increasing steps the model outputs the correct format, but it loses transfer points. We continue the RL stage with the model after 25 steps, because it has learned the game format already and has the smallest loss in transfer.
2. Self Play Spiral GRPO: Inspired by [SPIRAL](https://arxiv.org/abs/2506.24119) [[1]](https://arxiv.org/abs/2506.24119) and [GameSmith](https://arxiv.org/abs/2610.13995) [[2]](https://arxiv.org/abs/2610.13995), we adapt SPIRAL. The model plays itself on a fresh map each game; one seat is trained and each map is played twice, once from each seat. The reward is per game: +1 for a win, 0 for a draw, -1 for a loss, and an invalid move ends the game at -1.5. We chose to play out turns in parallel to eliminate first turn advantage.

**Datasets**
1. Teacher SFT data: Mistral Small 4 (119B, reasoning off) plays itself for 712 games on 8 map types. We drop draws, keep the winner's moves and drop shots that hurt the shooter more than the enemy: 2,180 moves.
2. Teacher SFT data, physics prompt: same as 1) but only 259 moves.
3. Game QA: 6,700 engine-checked questions (where a shot lands, damage, move outcome); 300 held out. Too hard for student and teacher: 1 to 4% and 7.5% right. Never trained on, evaluation only.
4. Transfer set: 1,275 items from 12 public benchmarks.

**Eval:**
1. Game skill rubrics: hit rate, damage dealt, self-damage, invalid answers.
2. Score vs a scripted bot: 30 games on each of the 8 map types (240 games), with the teacher on the same bot as reference.
3. 1,275 transfer items in maths, physics, general knowledge and tasks close to the game (planning, spatial reasoning, puzzles). See Appendix C for a breakdown.
4. 200 held-out questions about the game itself.

**Results**
We ran the eval for every checkpoint trained.

| | Base | SFT, 25 steps | SFT, 207 steps | **SFT 25 Steps + Self play 60 Updates** | Teacher |
|---|---|---|---|---|---|
| Score vs bot | 0.004 | 0.123 | 0.215 | **0.167** | 0.129 |
| Invalid answers | 77% | 4.7% | 1.1% | **0.9%** | 4.2% |
| Hit rate | 1.2% | 7.9% | 9.0% | 7.4% | 11.2% |
| Game length, rounds | 0.3 | 6.5 | 8.1 | 8.7 | 6.0 |
| Response length, tokens | 2,498 | 1,038 | 925 | 937 | 1,060 |
| Transfer | 0.368 | 0.296 | 0.233 | **0.321** | |
| Game QA, 200 questions | 1.5% | 3.4% | not measured | 3.3% | 7.5% |
| Looping replies (White Circle judge, 100 replies) | 43% | | | 12% | |

- **Plays on par with the teacher**: by reliability, not by aim: a quarter of the teacher's invalid answers, two thirds of its hit rate.
- **No positive transfer**: Transfer drops 0.368 to 0.321; the loss is in maths (0.62 to 0.48). Physics, general knowledge and near-game tasks stay within noise.
- **Long SFT is what costs transfer points**: 0.233 at 207 SFT steps vs 0.296 at 25 SFT steps.
- **Self-play regains the transfer loss**: from 0.296 at 25 SFT steps to 0.321 after 60 self-play updates.
- **Self-play collapses into passivity**: after about update 60 of self-play, the model has learned the game format and not to hurt itself, by shooting off the map. Games collapse into stalemates that hit the turn limit, and transfer seems to drop.

![Metrics over the training lineage](https://huggingface.co/datasets/CKL/agent-armageddon-assets/resolve/main/lineage-metrics.png)

*Interactive version: https://huggingface.co/spaces/CKL/agent-armageddon-report*

**Experiments**

*Rewards:* We compared 3 reward types, all one reward per game:
1. Plain outcome, as in SPIRAL [[1]](https://arxiv.org/abs/2506.24119): +1 / -1 for winning or losing the game. An invalid move ends the game at once (-1.5).
2. Shaped: the same, plus the health difference at the end of the game, and penalties for shots that leave the map or damage nobody, and for draws.
3. Soft invalid rule: plain outcome, but an invalid move only skips the turn instead of ending the game.

1\) performed best, but stagnated around 60 updates: the players turned pacifist and shot off the map until the game ran out (hit rate 15% to 2%, shots off the map 28% to 66%, half the games reaching the round limit).

2\) was not better after 20 updates, so we stopped it: more games lost to invalid moves (46% vs 29%) and a lower hit rate (8.9% vs 11.5%). The shaped terms were tiny next to win or loss (0.03 against 0.65 per game), so the model still learned almost only from the outcome.

3\) (run on the physics-prompt lineage, so not a clean comparison) made the model unreliable: invalid moves rose from 7% to 20% during training, where the hard rule had driven them from 34% to 1%. Under evaluation rules it lost 172 of 240 games by its own invalid move. It also turned passive.

No reward on the game's outcome taught aiming. The hard invalid rule was the only term that reliably changed behaviour.

![Self-play: the collapse into round-cap stalemates](https://huggingface.co/datasets/CKL/agent-armageddon-assets/resolve/main/stalemate.png)

*Interactive version: https://huggingface.co/spaces/CKL/agent-armageddon-report*

## Appendix

**Platforms used**
- **Halo**: all training. Teacher SFT and self-play GRPO run in Halo; we added our game as a Halo training environment (prompt per turn, engine-computed reward, invalid-move rule, per-game statistics).
- **White Circle**: evaluation of the model's reasoning traces. 12 plain-language policies judged on 100 matched first-round replies per model; looping replies fall from 43% (base) to 12% (submitted), see Results.
- **Modal**: training hardware. 1 H100 for SFT, 2 H100 for self-play (one trains, one serves the model for the games).
- **Mistral API**: the teacher (Mistral Small 4) for the SFT data and as the reference player against the bot and on the game questions. Mistral Vibe for small delegated tasks through our own agent harness.
- **Hugging Face**: storage and release of every checkpoint, the datasets and the model card; this write-up as a Space.
- **Own RTX 3090**: every evaluation in the tables (games against the bot, transfer set, game questions).

**A. Reward shapes of the 3 self-play runs** (one reward per game)

| | 1. Plain outcome | 2. Shaped | 3. Soft invalid rule |
|---|---|---|---|
| Win / loss | +1 / -1 | +1 / -1 | +1 / -1 |
| Health difference at the end | | + 0.5 x (enemy HP lost - own HP lost) / 100 | |
| Round limit, equal HP | 0 | -0.5 | -0.5 |
| Both die in the same round | 0 | -0.25 | -0.25 |
| Shots off the map | | -0.2 x their share | |
| Shots that damage nobody | | -0.1 x their share | |
| Own invalid move | -1.5, game ends | -1.5, game ends | turn skipped, -0.5 x share; three in a row: -1.5, game ends |
| Opponent's invalid move | +0.5 | health term only, if positive | 0 if three in a row |
| Round limit | 25 | 25 | 15 |
| Start model | SFT 25 steps | SFT 25 steps | SFT 25 steps, physics prompt |
| Updates run | 100 | 20 | 50 |

**B. Spend** (what we actually spent, including restarts; rounded; self-play stages are estimates from run time at 9.50 USD per hour on 2 H100, the rest from logs)

| What | Where | Spent |
|---|---|---|
| Teacher SFT data, all sets | Mistral API | about 17 USD |
| SFT, the full 207 steps (the 25 used: about 0.40 USD) | Modal, 1 H100 | 3 USD |
| Self-play, plain outcome, 100 updates (to update 60: about 55 USD) | Modal, 2 H100 | about 90 USD |
| Self-play, shaped reward, 20 updates | Modal | 16 USD |
| Physics prompt: 2 SFT runs + 50 self-play updates | Modal | about 37 USD |
| Aborted and restarted runs, smoke tests, early Modal evals | Modal | about 49 USD |
| **Modal total** | | **195 of 230 USD** |
| All evaluations in the tables (vs bot, transfer, game QA) | own RTX 3090 | 0 |

**The submitted model as we ran it, with restarts: about 55 USD of self-play. A clean single run is cheaper, see D.**

**C. Transfer set breakdown** (1,275 items, 12 public benchmarks; submitted model against the base on the same items and seed)

![Transfer benchmarks: submitted model against the base](https://huggingface.co/datasets/CKL/agent-armageddon-assets/resolve/main/transfer-sunburst.png)

*Interactive version: https://huggingface.co/spaces/CKL/agent-armageddon-report*

| Area / benchmark | Items | Base | Submitted | Change | Verdict |
|---|---|---|---|---|---|
| **All pooled** | 1275 | 0.368 | 0.321 | -0.047 | down |
| **General** | 80 | 0.425 | 0.338 | -0.087 | noise |
| &nbsp;&nbsp;MMLU-Pro | 80 | 0.425 | 0.338 | -0.087 | noise |
| **Maths** | 445 | 0.620 | 0.478 | -0.142 | down |
| &nbsp;&nbsp;AIME24 | 30 | 0.037 | 0.008 | -0.029 | down |
| &nbsp;&nbsp;AMC23 | 40 | 0.316 | 0.163 | -0.153 | down |
| &nbsp;&nbsp;GSM8K | 125 | 0.880 | 0.736 | -0.144 | down |
| &nbsp;&nbsp;MATH-500 | 250 | 0.608 | 0.456 | -0.152 | down |
| **Near transfer** | 500 | 0.264 | 0.290 | +0.026 | noise |
| &nbsp;&nbsp;ACPBench | 125 | 0.512 | 0.512 | +0.000 | noise |
| &nbsp;&nbsp;Reasoning-Gym [[4]](https://arxiv.org/abs/2505.24760) | 250 | 0.056 | 0.108 | +0.052 | noise (5 seeds) |
| &nbsp;&nbsp;SpatialEval-text | 125 | 0.432 | 0.432 | +0.000 | noise |
| **Physics** | 250 | 0.108 | 0.096 | -0.012 | noise |
| &nbsp;&nbsp;IPhO | 31 | 0.000 | 0.000 | +0.000 | noise |
| &nbsp;&nbsp;JEEBench-physics | 50 | 0.180 | 0.140 | -0.040 | noise |
| &nbsp;&nbsp;OlympiadBench-physics | 41 | 0.000 | 0.073 | +0.073 | noise |
| &nbsp;&nbsp;PHYSICS-en | 128 | 0.141 | 0.109 | -0.031 | noise |

"down" = the 95% interval of the change excludes zero; "noise" = it includes zero. AIME24 and AMC23 are sampled 8 times per item; every item counts once.

**D. Minimal reproducible recipe** (the shipped model in one clean run, no restarts, which is why it is below the spend in B; estimates from measured run times and prices)

| Stage | What is needed | Cost |
|---|---|---|
| Teacher data | 800 moves (25 steps x batch 32), about 260 teacher self-play games on the Mistral API | about 2 to 4 USD |
| SFT, 25 steps | 1 H100, about 10 minutes including model loading; batch 32, LR 1e-5 | about 0.80 USD |
| Self-play, 60 updates | 2 H100, about 4.5 hours (about 4.5 minutes per update); 128 moves and 2 optimizer steps per update, LR 1e-6 | about 42 USD |
| **Total** | | **about 45 USD** (up to 50 with the larger data estimate) |

Evaluation is not included: it ran on our own RTX 3090. The SFT stage alone, under 5 USD with its data, already reaches the teacher's score against the bot (0.123 vs 0.129).

**E. Hyperparameters of the shipped model** (value used, and why or where it comes from)

*E.1 Teacher data generation*

| Setting | Value | Why / source |
|---|---|---|
| Teacher model | Mistral Small 4 (`mistral-small-2603`), plays both seats against itself | Strong open model reachable by API |
| Reasoning setting | reasoning off ("reasoning none") | Teacher replies must be short visible reasoning plus boxed move |
| Temperature | 0.65 | More game variety than 0.3, fewer invalid replies than 1.0 |
| top_p | not sent, API default applies | Not pinned in code; logged per run |
| Max tokens | 4096 per reply | `dataset_gen.py` default `--max-tokens`; same cap as rollouts |
| Prompt | P1 (full rules, no examples, "reason step by step", one `\boxed{}` move) | SPIRAL [[1]](https://arxiv.org/abs/2506.24119)-style boxed-answer prompt |
| Round cap | 25 rounds | Provisional cap in settings; SPIRAL [[1]](https://arxiv.org/abs/2506.24119) and GameSmith [[2]](https://arxiv.org/abs/2610.13995) use 50 turns, our bot never reaches 25 |
| Games | 712 finished, 142 draws dropped, 570 kept; about 3,350 winner rows | Target was 50 per map type (400 games), extended until every type had enough decided games |
| Map types | 8 (T1 hills, T2 valley, T3 ridge, T4 islands, T5 steps, T6 canyon, T7 cells, T8 pillars); seeds 50,000,000+ | One game, so variety comes from maps; ranges disjoint from eval (90M), fresh eval (60M), self-play (70M) |
| Retries | 3 attempts per turn, 2 game restarts, 1 network retry on 429/5xx; failing seat aborts game | `crater15/selfplay.py` (`TG_ATTEMPTS`, `TG_MAX_RESTARTS`) and `dataset_gen.py` docstring |
| Row selection | Winner's replies only; draws and invalid-ended games dropped | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) rule "winning trajectories"; GameSmith [[2]](https://arxiv.org/abs/2610.13995) silent |
| Filter N1 | Drop row if shot hurt own worm more than enemy: about 3,350 -> 2,694 rows | Our own filter comparison, see appendix F; about 660 rows removed |
| Struck maps | 3 T7 maps removed (seeds 50700084, 50700088, 50700159) | Scene near-duplicates of evaluation maps |
| Per-type cap | About 273 rows per type, whole games: 2180 rows total | Balances map types |
| Cost | about 17 USD for all teacher work | From the run logs |

*E.2 SFT*

| Setting | Value | Why / source |
|---|---|---|
| Base model | `mistralai/Ministral-3-3B-Base-2512` @ `6f9c4b12a95b139af68670a6713616b757923735` | Smallest Ministral 3 base model; revision pinned as the hub head at the time |
| Rows | 2180 (`sft_n1_273.jsonl`) | Output of section 1 |
| Steps run / step used | 207 planned and run; step 25 used | Step 25 chosen: first checkpoint with valid replies 0.943 (40-game check) and transfer 0.296 vs 0.233 at step 207 |
| Batch size | 32 (4 per device x 8 accumulation) | GameSmith [[2]](https://arxiv.org/abs/2610.13995) Table 12 effective batch 32 |
| Learning rate | 1e-5 | GameSmith [[2]](https://arxiv.org/abs/2610.13995) Table 12; no sweep (neither paper swept) |
| Scheduler | Cosine; at step 25 LR still about 0.98e-5 | GameSmith [[2]](https://arxiv.org/abs/2610.13995) (cosine decay); step 25 is mid-run, not annealed |
| Warmup | 0.03 of steps (about 6 steps) | GameSmith [[2]](https://arxiv.org/abs/2610.13995) 3 percent warm-up |
| Optimizer | AdamW; betas not recorded | Trainer default; the config sets no optimizer key |
| Weight decay | 0.0 | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) RL uses 0.0, GameSmith [[2]](https://arxiv.org/abs/2610.13995) SFT silent; Mistral repo suggests 0.1 |
| Gradient clipping | max norm 1.0 | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) Table 6 value reused |
| Epochs seen at step 25 | 25 x 32 = 800 rows = 0.37 pass (69 steps per pass; 3 passes planned) | 3 passes planned, below GameSmith [[2]](https://arxiv.org/abs/2610.13995)'s 8, since one game repeats less |
| Max sequence length | 8192, no packing | Config; replies capped at 4096 tokens in the data |
| Precision | bf16, flash_attention_2, gradient checkpointing | Config |
| LoRA or full | Full fine-tune; vision tower and projector frozen | Full fine-tune; Mistral also froze the vision encoder |
| Loss masking | Completion only: marker "Reply:\n" + reply + end token; prompt masked | `train_on_completions_only`; marker without leading blank line, else 0 of 3,885 rows matched |
| Seed | 20261212, data_seed 20261213 | `results/configs/seeds.yaml` |
| Hardware | 1 x H100 (Modal), 37.9 min for 207 steps, 3.00 USD | From the run logs |
| Checkpoints | Weights only every 25 steps | Config |
| Loss at step 25 | 0.538 (step 1 0.836, step 207 0.251) | From the run logs |

*E.3 Self-play GRPO*

| Setting | Value | Why / source |
|---|---|---|
| Environment | `crater_p1_selfplay`, P1 prompt (same as teacher), Halo `environmental.py`, one episode per seat | Matches the SFT format exactly; SPIRAL [[1]](https://arxiv.org/abs/2506.24119)-style self-play |
| Opponent | Current policy, same vLLM server, temp 1.0, top-p 1.0, 4096 tokens | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) self-play; no frozen opponent |
| Seats trained | One seat per episode (the learner); the opponent's replies are generated and discarded. Each map is played twice, once with the learner in each seat (`episodes_per_map` 2) | Halo environment design; simultaneous play, so no seat baseline needed |
| Moves per update | 128: whole games until at least 128 moves, exactly 128 reply rows kept at random | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) batch of 128 moves |
| Group size | 16 episodes per block (`num_generations` 16), whole batch is one group | Halo environmental setup |
| Optimizer steps per update | 2 (`num_iterations` 2; batch 1 x accumulation 16) | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) 2 passes per batch |
| Learning rate | 1e-6 constant | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) Table 6; GameSmith [[2]](https://arxiv.org/abs/2610.13995) RL also 1e-6; GlyphBench [[10]](https://arxiv.org/abs/2609.34214) shows 5e-6 helps but not tried |
| Scheduler / warmup | Constant, no warm-up | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) |
| Optimizer, decay, clipping | AdamW, weight decay 0, max grad norm 1.0; betas not recorded | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) Table 6 (AdamW 0.9, 0.95); our yaml sets no betas |
| KL term | None (`beta` 0.0), clip epsilon 0.2 | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) `--beta 0`; MARSHAL [[8]](https://arxiv.org/abs/2510.15414) (0.2) and Negotiation [[9]](https://arxiv.org/abs/2610.06204) (0.04) use KL but need a reference model |
| Loss | `dapo` loss type, `train_on_sampled_tokens` true | Halo option; SPIRAL [[1]](https://arxiv.org/abs/2506.24119) uses a Dr.GRPO-style token sum, exact equivalence not recorded |
| Advantage normalisation | Centred on whole-batch mean, no std scaling (`scale_rewards` none), degenerate groups dropped | Keeps the invalid penalty worse than a loss; SPIRAL [[1]](https://arxiv.org/abs/2506.24119) no std scaling |
| Reward | Win +1, draw 0, loss -1 | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) zero-sum payoff |
| Invalid-move rule | Own invalid or cut-off reply -1.5 and match ends; opponent invalid +0.5; both invalid -1.5 | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) code (-1.5 / +0.5); STRATAGEM [[5]](https://arxiv.org/abs/2604.17696) also punishes empty output; cut-offs trained on, not masked |
| Round cap | 25 (`max_turns` 25) | Same as teacher data; reaching the cap is a draw (SPIRAL [[1]](https://arxiv.org/abs/2506.24119) rule) |
| Rollout sampling | Temperature 1.0, top-p 1.0, top-k off, max 4096 tokens | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) and GameSmith [[2]](https://arxiv.org/abs/2610.13995) both 1.0; 4096 is SPIRAL script cap |
| Maps per update | Number of games varies with game length, not recorded as a fixed number; 128 moves kept | Whole games are played until 128 moves exist |
| Map seed policy | Seeds 70,100,000..70,899,999; index stride 7; start must pass validity rule (37 percent of plain seeds fail) | Disjoint from eval; wrap fix after an index limit crash at optimizer step 112 (update 56) |
| Updates run / shipped | 100 planned and run (200 steps); update 60 = step 120 shipped | Update 60 chosen after seeing collapse after about update 62 (selection effect) |
| Checkpoints | Weights every 20 steps (every 10 updates); rolling full state every 20 steps | Config |
| Hardware | 2 x H100 in one Modal container: trainer GPU 0, vLLM 0.32.0 server GPU 1; weights pushed every step | From the run logs |
| Seeds | trainer 20261212, data 20261213, vLLM 20261214, environment run_seed 20261215 | `results/configs/seeds.yaml` |
| Resume | Attempts 1-3 crashed at optimizer step 112 (update 56) on the map limit; step 120 came from attempt 4, resumed from step 100 | RNG not bit-identical to an uninterrupted run |
| Parent | The SFT checkpoint at step 25, full fine-tune, vision tower frozen | From the run logs |

*E.4 Evaluation*

| Setting | Value | Why / source |
|---|---|---|
| Games | 240 fixed maps, one game per map (fixed-map set, seed range 90M) | Our own sizing; noise about +-0.06 at this size |
| Opponent bot | `bot:naive:12` (aims properly, aim noise sd 12) | Our own bot; base scores 0.0042 against it |
| Seats | Parity seats (alternating), no seat swap | Our evaluation settings |
| Sampling settings | Temperature 0.6, top-p 0.95, sampling seed 0 | SPIRAL [[1]](https://arxiv.org/abs/2506.24119) evaluation values (0.6 / 0.95) |
| Max tokens | 4096 reply tokens | Same cap as training |
| Prompt and cap | P1, round cap 25, base wrapper "Reply:" | Same as training |
| Strict invalid rule | Missing box, unparsable, wrong fields or cut off ends the match as a loss for the offender; no tolerant parser | Model card: 18/240 games (7.5 percent) end this way |
| Score | Win 1, draw 0.5; map bootstrap 95 percent plus Wilson interval | final_table: 0.1667 [0.127, 0.210] |
| Transfer set | 1,275 items from 12 public benchmarks, frozen subsample, see appendix C | The subsample itself is not published |
| Transfer seed and sampling | Seed 20261217 (second seed 20261218), temperature 0.6, top-p 0.95, cap 4096; one seed per model | Per-item samples vary by set (8 for AMC23, AIME24); seed role not recorded |
| Hardware | Our own RTX 3090, vLLM 0.32.0, bf16 | Differs from Modal H100 by a few hundredths, not mixed in one comparison |
| Fresh-map eval | 3 seeds x 96 new maps: submitted model 0.193, base 0.000 | The official eval command |

Sources named in the tables: SPIRAL [[1]](https://arxiv.org/abs/2506.24119), GameSmith [[2]](https://arxiv.org/abs/2610.13995), STRATAGEM [[5]](https://arxiv.org/abs/2604.17696), MARSHAL [[8]](https://arxiv.org/abs/2510.15414), the negotiation study [[9]](https://arxiv.org/abs/2610.06204), GlyphBench [[10]](https://arxiv.org/abs/2609.34214), GameTalk [[11]](https://arxiv.org/abs/2601.16276), Ministral 3 [[12]](https://arxiv.org/abs/2601.08584). SPIRAL and GameSmith are the sources of the values we adopted; the others are comparison points.

**F. Teacher data filter options**

Each rule decides which of the winner's moves are kept for supervised training. A shot "hits the enemy" if its own blast damaged the enemy. "Self-damage" means its own blast damaged the shooter. Numbers are for the simultaneous-play teacher set of 3,353 winner moves (569 winning games), before the final per-map-type balancing that gives the 2,180 moves we trained on. They are therefore from a larger, earlier version of the dataset, not from the final 2,180.

| Filter rule | Moves kept | Share of kept shots that hit the enemy | Share with self-damage | Note |
|---|---|---|---|---|
| No filter (the papers' rule: keep every winner move) | 3,353 | 15.0% | 24.5% | Reference. About one in five shots (19.7%) hurt the shooter more than the enemy. |
| Drop every shot that damaged the shooter at all | 2,532 | 6.6% | 0.0% | Teaches safe shots that miss: the hit rate falls by more than half. |
| Same, and also drop shots that left the map | 1,772 | 9.5% | 0.0% | Keeps only 53% of moves. |
| Drop shots that hurt the shooter more than the enemy (used) | 2,694 | 12.2% | 6.0% | Keeps 80% of moves and keeps trades where the enemy loses at least as much. |
| Same, and also drop shots that left the map | 1,934 | 17.1% | 8.4% | Higher hit rate, but keeps only 58% of moves. |
| Strictest shot rule, additionally drop shots landing more than 15 columns from the enemy | 763 | 22.0% | 0.0% | Keeps 23% of moves and trains almost only on close-range shots. |
| Drop whole games the winner won mostly because the loser hurt itself (over 50% of the loser's health loss) | 1,471 | 18.8% | 26.8% | Throws away more than half the moves and leaves self-damage unchanged. |
| Same, with a 75% threshold | 2,501 | 17.3% | 25.3% | Mild effect; self-damage is still common. |
| Drop every self-damaging shot, plus the 75% game rule | 1,868 | 8.1% | 0.0% | No better than dropping self-damaging shots alone. |

We chose "drop shots that hurt the shooter more than the enemy". A stricter "no self-damage at all" rule teaches safe shots that miss, because a shot that hits a nearby enemy usually splashes the shooter too. The chosen rule removes the clearly bad shots (net-negative shots fall from 19.7% to 0%) while keeping most of the data and most of the hits.

**G. Our self-play settings against [SPIRAL](https://arxiv.org/abs/2506.24119) [[1]](https://arxiv.org/abs/2506.24119) and [GameSmith](https://arxiv.org/abs/2610.13995) [[2]](https://arxiv.org/abs/2610.13995)**

"Not stated" means the source does not give the value. Where the SPIRAL paper and its released code differ, both are shown.

| Setting | SPIRAL | GameSmith | Ours |
|---|---|---|---|
| Model size | 4B base model (Qwen3-4B-Base) | Four models, from 4B to 9B (Qwen3-4B and 8B Base, Mistral-Nemo-Instruct, GLM-4-9B) | 3B base model (Ministral 3 3B Base) |
| Games | 3 (TicTacToe, Kuhn Poker, Simple Negotiation) | 22 of 26 generated game families, many variants each | 1 game, played on 8 map types |
| Opponent | The current model itself, live, in both seats | A copy of the current model with no gradient through it | The current model itself, same server, no frozen opponent |
| Seats trained | Both | Both (gradients summed) | One seat per game; the opponent's replies are discarded. Each map is played twice, once from each seat |
| Batch (moves per update) | 128 | 128 | 128 |
| Optimizer steps per batch | 2 | Not stated | 2 |
| Learning rate | 1e-6, constant | 1e-6 | 1e-6, constant, no warm-up |
| KL term | None | None | None (clip range 0.2, as in both papers) |
| Advantage baseline | Role-conditioned advantage estimation: a separate running average per game and per seat (decay 0.95) | A blend of the current batch mean for the same game variant and seat with a fitted prior, plus a per-move position value | No per-seat baseline: rewards are centred on the whole-batch mean, with no standard-deviation scaling, because both seats move at the same time. Groups with no spread are dropped |
| Reward and draw value | Win +1, loss -1, draw 0 | Same terminal return, draw 0 | Win +1, loss -1, draw 0 |
| Invalid-move handling | Offender -1.5, the other player +0.5, game ends (values from the code, not the paper) | Illegal move is penalised without stopping the engine; reward value not stated. A reply over the length limit gets -1.5 | Own invalid or cut-off reply -1.5 and the match ends; opponent +0.5; if both are invalid, both get -1.5. Cut-off replies are trained on, not masked |
| Max tokens per reply | 8,192 in the paper, 4,096 in the released script | 16,384 | 4,096 |
| Turns per game cap | 50 turns, a draw if reached | 50 turns | 25 rounds, a draw if reached |
| Sampling temperature | 1.0 (top-p 1.0) | 1.0 (top-p 1.0) | 1.0 (top-p 1.0) |
| Number of updates | 400 | 200 | 100 planned and run; the model at update 60 was shipped |
| Prior SFT stage | None (starts from the base model) | Yes: fine-tuned first on 8,208 teacher self-play records | Yes: fine-tuned first on 2,180 filtered teacher moves (checkpoint at step 25 of a 207-step run) |

*Where we deviate from SPIRAL*

- One game on many maps instead of three different games, with a 3B model instead of 4B.
- Both seats play simultaneously, so we use one whole-batch baseline instead of a separate running baseline per seat.
- We start from a supervised fine-tuned model (teacher moves, filtered), while SPIRAL starts from the raw base model.
- We run 100 updates, a quarter of SPIRAL's 400, with the same learning rate, so the total amount of training is much smaller.
- Games are capped at 25 rounds instead of 50 turns.
- Only one seat of each game is trained on; SPIRAL trains on both.
- A both-invalid round is penalised for both players, a case SPIRAL's alternating-turn loop never has.

**H. How to reproduce**

| Step | What | Where |
|---|---|---|
| Code | The game, the training environment and all tools | Public fork of `whitecircle/halo`: https://github.com/C-K-Loan/halo, branch `ft-hf` (Halo v1.3.0 plus our code in `crater-live/`); branch `ft-mistral` holds the same code for the other track. |
| Model | The shipped checkpoint (SFT 25 steps + self-play 60 updates) | `CKL/Ministral-3B-Armageddon-0.1`, folder `ckpt/step-0120` (https://huggingface.co/CKL/Ministral-3B-Armageddon-0.1/tree/main/ckpt/step-0120) |
| 1. Teacher data | Generate the teacher's self-play games and apply the filter, or download the dataset | `cd crater-live && python3 -m crater15.dataset_gen run --go --per-type <N> --hard-usd <X> --max-usd <Y> --concurrency 8`, then `python3 -m crater15.export_n1 --mode sim` and `python3 -m crater15.cap_n1 --target 273` (needs `MISTRAL_API_KEY`; API sampling is not deterministic) / or download `sft_n1_273.jsonl` from https://huggingface.co/datasets/CKL/agent-armageddon-teacher-v1 (goes public at submission) into `crater-live/results/crater15_dataset/` |
| 2. SFT | 25 steps on the teacher's moves | `bash crater-live/tools/train_stage.sh sft T2_sft competition/recipes/T2_sft.yaml <RUN_DIR_T2> - crater-live/results/crater15_dataset/sft_n1_273.jsonl`; config `competition/recipes/T2_sft.yaml`; keep `ckpt/checkpoint-25` |
| 3. Self-play | 60 updates from the SFT checkpoint | `PARENT_CKPT=<RUN_DIR_T2>/ckpt/checkpoint-25 CUDA_VISIBLE_DEVICES=0,1 VLLM_CMD="vllm serve" bash crater-live/tools/train_stage.sh rl T4_selfplay competition/recipes/T4_selfplay.yaml <RUN_DIR_T4> <RUN_DIR_T2>`; config `competition/recipes/T4_selfplay.yaml`; the shipped model is `<RUN_DIR_T4>/ckpt/checkpoint-120` (update 60) |
| 4. Evaluate | Score a model against the scripted bot on fresh maps, with a seed | `python3 crater-live/tools/eval_fresh.py --model <base or repo@folder> --seed <S>` (path confirmed: `crater-live/tools/eval_fresh.py`; `--fake` runs the whole path without a GPU) |
| Expected result | 96 new maps for each of 3 seeds | Shipped model 0.193 (seeds 1 to 3), base 0.000 |
| Hardware and time | See appendix D | 1 H100 for SFT, 2 H100 for self-play, any 24 GB GPU for evaluation |

Seeds: training seeds 20261212 / 20261213 / 20261214 are fixed in `train_stage.sh`; evaluation seeds are `--seed 1`, `2`, `3`. Base: Halo v1.3.0 (competition base commit `db5cca3f`), trainer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, vLLM 0.32.0; student `mistralai/Ministral-3-3B-Base-2512` at revision `6f9c4b12a95b139af68670a6713616b757923735`. First steps after a fresh checkout, from the repo root: `cp crater-live/halo-image/hopper-1.3.0/registry.py halo/environments/registry.py`, then `patch -p1 --no-backup-if-mismatch < crater-live/halo-image/patches/pr469_engine_view.patch`, then `export PYTHONPATH=$PWD:$PWD/crater-live HALO_DIR=$PWD`. Full steps: `crater-live/REPRODUCE.md`.

**I. One reply of the submitted model** (round 1 of a fresh-map game, trimmed; [...] marks cuts)

State given to the model: own worm A1 at x=90, HP 100; enemy B1 at x=45, HP 100; wind -9 (blows left); mine at x=65.

> Current state: Team A: worm A1 at x=90, HP=100. Team B: worm B1 at x=45, HP=100. Wind: -9 (blows left). Mines: x=65. [...]
> Strategic goals: 1. Reduce the enemy worm's HP. 2. Preserve our own worm's HP. [...]
> Let's verify: After walking left 12: x=78. Jumping left 8: x=70. Distance to enemy worm: 70-45=25. [...]
> Calculating shot: From x=70, aim towards x=45: 25 columns to the left. [...] Power: High enough to reach 25 columns. Example: `bazooka angle=80 power=100` (since 100 is the max power)
>
> \boxed{walk=-12 jump=left bazooka angle=80 power=100}

Result: the shot exploded 0.9 columns from the enemy, 32 damage, none taken. The reply shows the typical pattern: the state is read correctly and the move is valid, but angle and power are chosen without a calculation; here the strong wind carried the shot onto the target.

## Reproduce, third-party materials, platforms

**How to reproduce.** Evaluation of the public checkpoint (1 GPU, vLLM; 13 to 18 minutes per seed on an RTX 3090): `python3 crater-live/tools/eval_fresh.py --model CKL/Ministral-3B-Armageddon-0.1@ckpt/step-0120 --seed 1` (base: `--model base`; seeds 1, 2, 3). Training: SFT `bash crater-live/tools/train_stage.sh sft T2_sft competition/recipes/T2_sft.yaml <RUN_DIR_T2> - crater-live/results/crater15_dataset/sft_n1_273.jsonl` (keep checkpoint-25), then self-play `PARENT_CKPT=<RUN_DIR_T2>/ckpt/checkpoint-25 CUDA_VISIBLE_DEVICES=0,1 VLLM_CMD="vllm serve" bash crater-live/tools/train_stage.sh rl T4_selfplay competition/recipes/T4_selfplay.yaml <RUN_DIR_T4> <RUN_DIR_T2>` (submitted model = checkpoint-120), or on Modal `modal run crater-live/tools/modal_app.py::run_stage --stage T2_sft|T4_selfplay --run-id lineage1`. Configs: `competition/recipes/`. Every command, pin and seed: `crater-live/REPRODUCE.md`. The transfer and maths-QA items are private, so those two numbers cannot be re-run by others.

**Third-party materials.** Models: `mistralai/Ministral-3-3B-Base-2512` @ `6f9c4b12a95b139af68670a6713616b757923735` (Apache 2.0, student); Mistral Small 4 (`mistral-small-2603`, reasoning off, via the Mistral AI API, teacher). Data: our own teacher set `CKL/agent-armageddon-teacher-v1`; evaluation items from 12 public benchmarks (Appendix C), evaluation only. Software: Halo 1.3.0 (images `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `...:vllm-0.32.0-1.3.0`), vLLM 0.32.0, mistral_common 1.13.1, reasoning-gym 0.1.25. Methods: SPIRAL [[1]](https://arxiv.org/abs/2506.24119) and GameSmith [[2]](https://arxiv.org/abs/2610.13995) (hyperparameters, Appendix G).

**Platforms used.** Modal: all training, 1 H100 for SFT and 2 H100 (trainer + vLLM rollout server) for self-play, through Halo 1.3.0; about 195 of 230 USD of credit for the whole project (the submitted model alone about 45 to 50 USD for a minimal rerun). Mistral AI API: teacher data, about 17 USD. White Circle: offline judging of the reasoning traces, 12 plain-language policies on saved replies of the base and the submitted model through Halo's White Circle integration (US region, about 1,100 judge calls); results in the Results table and the chart Judged by White Circle policies. The judging was done after training on evaluation replies and was not used as a training reward. Hugging Face Hub and Spaces: checkpoints, datasets, the play Space `CKL/agent-armageddon-play` and the report Space `CKL/agent-armageddon-report`. GitHub: code. Own RTX 3090: all evaluation. Claude Code: coding and orchestration.

## References

[1] [SPIRAL: Self-Play on Zero-Sum Games Incentivizes Reasoning via Multi-Agent Multi-Turn Reinforcement Learning](https://arxiv.org/abs/2506.24119)

[2] [GameSmith: Scaling Zero-Sum Self-Play with Synthesised Games](https://arxiv.org/abs/2610.13995)

[3] [Play to Generalize: Learning to Reason Through Game Play](https://arxiv.org/abs/2506.08011)

[4] [REASONING GYM: Reasoning Environments for Reinforcement Learning with Verifiable Rewards](https://arxiv.org/abs/2505.24760)

[5] [Stratagem: Learning Transferable Reasoning via Trajectory-Modulated Game Self-Play](https://arxiv.org/abs/2604.17696)

[6] [Enigmata: Scaling Logical Reasoning in Large Language Models with Synthetic Verifiable Puzzles](https://arxiv.org/abs/2505.19914)

[7] [Solving Physics Olympiad via Reinforcement Learning on Physics Simulators](https://arxiv.org/abs/2604.11805)

[8] [MARSHAL: Incentivizing Multi-Agent Reasoning via Self-Play with Strategic LLMs](https://arxiv.org/abs/2510.15414)

[9] [Do Small Language Models Learn to Negotiate? A Controlled Scaling Study of RL-Trained Sellers](https://arxiv.org/abs/2610.06204)

[10] [GlyphBench: A Playground for Language-Model Reinforcement Learning](https://arxiv.org/abs/2609.34214)

[11] [GameTalk: Training LLMs for Strategic Conversation](https://arxiv.org/abs/2601.16276)

[12] [Ministral 3](https://arxiv.org/abs/2601.08584)
