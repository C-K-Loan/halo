# T4_selfplay_f1 final log review (READ-ONLY, measured)

Numbering: update u = 1..100 (1-based) = collection x=u-1 = p1_games update_index 2(u-1) = optimizer steps 2u-1 and 2u = completions/persample shard 2u-1. Sources: Volume W/stages/T4_selfplay_f1 (events, p1_games, ckpt/updates.jsonl, persample, completions), local feed T4f1.jsonl, results/overview_cache/rubric_series.json. Own-invalid = share of games ended by the own side's invalid move (p1_games deduped by (update_index, game_id); pre-resume snapshot ignored).

## MAP VERDICT + 336): maps SAME before and after the wrap

- Second independent check same code path as the env (crater_p1.core.resolve_map, run_seed 20261215, valid_starts on, random slots 0-31), 200 maps each, scripted bot = crater15.policies naive oracle (crater.oracle.best_action) shooting a static enemy for up to 3 shots (both seats, 400 trials per group):
  - PRE update_index 0-110: type mix T1..T8 12/13/20/10/11/8/15/12 %; start distance 57.2 (sd 23.9); |height diff| 6.2 (sd 6.3); |wind| 5.4; start invalid 0 %; oracle hit within 3 shots 50.3 % (1st shot 46.8 %).
  - PRE update_index 90-110 (k counter already wrapped past 99999, old code too): mix 8/11/10/16/12/20/10/13 %; dist 57.7; dh 7.0; wind 5.2; hit within 3 shots 47.8 %.
  - POST update_index 112-198: mix 9/12/15/13/14/14/11/12 %; dist 57.6 (sd 24.5); dh 7.7 (sd 8.3); wind 5.2; start invalid 0 %; hit within 3 shots 49.3 % (1st shot 46.3 %). Seed overlap pre/post: 0.
  Differences are within sampling noise (200 maps, sd of distance ~24 -> se 1.7). Maps are the same.
- First check (the real logged games, p1_games seed/map_type, rebuilt with core.new_game): u40-55 (256 maps): distance 57.8, |height diff| 6.9, |wind| 5.4; u60-100 (360 maps): 56.4 / 7.4 / 5.1; per-update values flat; 0 repeated seeds of 1312 maps in the run.
- Index sequence: game index m = update_index*128 + slot//2; k = (7m + j + 20748) mod 100000 (offset from run_seed, verified against logged seeds, e.g. seed 70620784 = slot 10 candidate j=1). The formula is IDENTICAL before and after the fix: only removed the refusal (RuntimeError) at m >= 14285 (update_index 112 = u57, the crash). The k counter already wrapped past 99999 at m=11322 (update_index ~89, u45) in both old and new code because of the offset. (update_index, u, m, k): 106 (u54) m13568-13583 k15724-15829; 108 (u55) m13824-13839 k17516-17621; 110 (u56) m14080-14095 k19308-19413; 112 (u57) m14336-14351 k21100-21205; 114 (u58) m14592-14607 k22892-22997; 116 (u59) m14848-14855 k24684-24733. Smooth +1792 per update, no jump. Repeats do not occur because only 8-16 of the 128 reserved indices per update are played, and a repeat also needs the same random type (1 in 8).
- Reach: max bazooka range v^2/g = 160 columns > map width 120. 5 post-wrap logged games (u73, 76, 85, 97, 100): best bazooka (power 100, angle scan) lands 0.1-2.2 columns from the enemy (blast radius 6), all reachable; 5 pre-wrap games: 4 of 5 within 2.3, one (dist 97) 9.1.
- Behavior timeline (rubric_series, game-weighted): round-cap endings u1-56 0.3 %, u57-60 1.8 %, u61-70 5.7 %, u71-85 26.6 %, u86-100 54.6 %; kill+double kill 73/85/78/56/28 %. Hit rate 0.15 (u44-61) -> 0.07-0.09 (u64-70) -> 0.05 (u72-78) -> 0.02-0.04 (u80+); shots off-map 0.2-0.35 (u44-61) -> 0.4-0.7 (u62+) -> 0.6-0.8; rounds 6-7 -> 13 (u68-70) -> 21-24 (u82+). The change starts about u62-64 and is gradual (largest u72-84), not a step at u57. Hypothesis (a) learned passivity (shoot off map, play to the cap) fits; (b) maps differ is rejected.
- Reconcile 'last 5' (u96-100): own-invalid 0.013, reward +0.175 (feed; 02:48 hourly +0.100 was a partial set), tokens 1195 (feed). The invalid drift RECOVERED but the passive behavior did not: u96-100 rounds 20.1, hit 1.9 %, off-map 66 %, dealt 46 vs 76 early.
- T4b: same run_seed 20261215 (same offset 20748), so same maps as T4 at the same update_index. Config max_steps 60 = 30 updates: update_index <= 58, m max 7551, k max ~73,600: never wraps (k wrap needs m >= 11322, repeats m >= 14286). If 50 updates (update_index <= 98): m max 12671, k wraps in the last ~5 updates but never reaches the repeat region or the old refusal (m 14285).

## (A) Audit of the resumed table

- OK  updates.jsonl: 200 rows, updates 1..200 each exactly once, no gap, no duplicate (pre-resume rows in SUPERSEDED_pre_resume_1212, sha256 in COPYOFF_MANIFEST).
- OK  persample: 100 shards (odd update numbers 1..199), log_audit: no duplicate ids; 100 completions folders (00001..00199, rank00.parquet).
- OK  events: attempt 1 crashed at update row 112 (last ckpt 100); attempts 2 and 3 resumed from checkpoint-100 and failed again at the same refusal (rc 1 at 20:50, 21:17); attempt 4 (after the wrap fix) 21:33 to 01:55:29Z rc 0, last_update_row 200, last_ckpt_step 200. LEDGER 33,901 s of 45,000 s cap. DONE and FINAL_PATH present.
- OK  p1_games: 3184 lines, 560 duplicates from resume append; dedupe (last wins) gives 100 collections (update_index 0..198 even). NOTE games per collection: 48 (u1-5) -> 32 -> 16 (from ~u59), so late per-update rates are coarse (own-invalid steps of 1/16).
- OK  checkpoints: all 10 dirs present (checkpoint-20..200 steps = updates 10..100) with model.safetensors, config, tokenizer, trainer_state, scheduler; checkpoint-200 also optimizer.pt, rng_state.pth, full_state_manifest.json.
- PROBLEM  checkpoint sha256: only checkpoint-200 has hashes (full_state_manifest.json, model.safetensors a0f60ae6...c14e8, 'sampled' not full). checkpoint-20..180: no sha256 recorded anywhere readable (COPYOFF manifest never copies ckpt/; hf_upload.json has sizes only). Computing them needs reading the weights (not done).
- OK  final upload: hf_upload.json ok true, problems [], repo CKL/agent-armageddon-t4-selfplay (renamed from crater-t4-selfplay), public false; uploaded final model + configs + tokenizer + trainer_state + ckpt/step-0100 and step-0160 (7,698,241,104 bytes each model.safetensors); upload 71.6 s, verify 23.4 s (size check, not hash); left on Volume: checkpoint-20/40/60/80/120/140/180.
- PROBLEM (minor)  provenance: log_audit FAIL x3: halo git sha (not a git repo), pip freeze vLLM missing, num_attended_tokens_seen not logged. PASS: config + sha, resolved config, crater tree sha256 (394 files), snapshot, data sha256 (3), model revision (T2_sft checkpoint-25), seeds, trainer pip freeze, run_provenance (attempt2-4 + final), env.json, log_audit, PRESTEP_OK. WARN x13: metrics only on odd rows (cov 50 %), expected.
- NOTE  persample 'invalid' is false in all rows of the checked updates even for games ended invalid; use p1_games own_invalid_reason instead.

## (B) Rubric windows (MEASURED)

| window | games | own-invalid | opp-invalid | reward | hit/shot | shots hurt self | dealt / taken | rounds | off-map | reply tokens (feed) | cut-off (episode trunc. rate) | bazooka share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| u1-5 | 208 | 0.341 | 0.279 | -0.364 | 0.109 | 0.255 | 40 / 41 | 4.1 | 0.36 | 1044 | 0.000 | 0.967 |
| u46-50 | 160 | 0.094 | 0.069 | -0.094 | 0.151 | 0.310 | 76 / 74 | 5.9 | 0.28 | 795 | 0.000 | 0.994 |
| u61-65 | 112 | 0.071 | 0.080 | +0.019 | 0.110 | 0.165 | 75 / 70 | 9.3 | 0.48 | 898 | 0.000 | 0.997 |
| u96-100 | 80 | 0.013 | 0.087 | +0.175 | 0.019 | 0.039 | 46 / 37 | 20.1 | 0.66 | 1195 | 0.000 | 0.999 |

Weapon mix: bazooka 97-100 % everywhere (grenade 3.3 %, 0.6 %, 0.3 %, 0.1 %). Reward = feed episode/reward mean. Tokens = feed reply_tokens; persample mean per reply is ~15 % higher. episode/truncation_rate is 0 in all windows; reply-level cut-offs from persample are in (C).

## (C) Late drift, u60..100

own-inv = own-invalid game share; reward = feed episode/reward; tok feed / tok ps = mean reply tokens (feed / persample); cut = share of persample replies with cut_off true.

| u | own-inv | reward | tok feed | tok ps | cut |
|---|---|---|---|---|---|
| 60 | 0.031 | -0.125 | 850 | 1013 | 0.008 |
| 61 | 0.125 | -0.219 | 844 | 983 | 0.000 |
| 62 | 0.000 | +0.125 | 883 | 1011 | 0.000 |
| 63 | 0.094 | +0.031 | 903 | 1055 | 0.000 |
| 64 | 0.000 | +0.000 | 906 | 1055 | 0.000 |
| 65 | 0.062 | +0.156 | 952 | 1124 | 0.000 |
| 66 | 0.125 | +0.094 | 935 | 1066 | 0.000 |
| 67 | 0.000 | +0.344 | 957 | 1086 | 0.000 |
| 68 | 0.062 | +0.219 | 945 | 1100 | 0.000 |
| 69 | 0.188 | -0.281 | 934 | 1119 | 0.000 |
| 70 | 0.188 | -0.250 | 1029 | 1170 | 0.008 |
| 71 | 0.000 | -0.062 | 1041 | 1224 | 0.000 |
| 72 | 0.188 | -0.266 | 1201 | 1282 | 0.016 |
| 73 | 0.000 | +0.000 | 1071 | 1209 | 0.000 |
| 74 | 0.250 | -0.375 | 1232 | 1264 | 0.008 |
| 75 | 0.125 | -0.219 | 1159 | 1316 | 0.008 |
| 76 | 0.188 | -0.156 | 1103 | 1239 | 0.000 |
| 77 | 0.000 | -0.094 | 1079 | 1221 | 0.000 |
| 78 | 0.125 | -0.094 | 1040 | 1212 | 0.000 |
| 79 | 0.062 | +0.062 | 1086 | 1221 | 0.000 |
| 80 | 0.062 | -0.156 | 1115 | 1273 | 0.000 |
| 81 | 0.000 | +0.469 | 1088 | 1282 | 0.000 |
| 82 | 0.188 | -0.344 | 1103 | 1266 | 0.008 |
| 83 | 0.000 | +0.188 | 1180 | 1347 | 0.000 |
| 84 | 0.000 | +0.406 | 1167 | 1340 | 0.000 |
| 85 | 0.125 | -0.188 | 1286 | 1387 | 0.016 |
| 86 | 0.125 | -0.125 | 1269 | 1434 | 0.008 |
| 87 | 0.125 | +0.000 | 1268 | 1496 | 0.008 |
| 88 | 0.250 | -0.188 | 1473 | 1609 | 0.023 |
| 89 | 0.375 | -0.594 | 1528 | 1498 | 0.016 |
| 90 | 0.062 | -0.031 | 1250 | 1407 | 0.000 |
| 91 | 0.062 | +0.031 | 1225 | 1393 | 0.000 |
| 92 | 0.000 | -0.188 | 1261 | 1399 | 0.000 |
| 93 | 0.062 | -0.094 | 1240 | 1408 | 0.000 |
| 94 | 0.000 | +0.094 | 1187 | 1371 | 0.000 |
| 95 | 0.062 | +0.062 | 1129 | 1322 | 0.000 |
| 96 | 0.000 | +0.500 | 1157 | 1298 | 0.000 |
| 97 | 0.000 | +0.094 | 1172 | 1303 | 0.000 |
| 98 | 0.000 | -0.062 | 1190 | 1418 | 0.000 |
| 99 | 0.000 | -0.094 | 1275 | 1393 | 0.000 |
| 100 | 0.062 | +0.438 | 1181 | 1389 | 0.000 |

5-update means of own-invalid: u60-64 0.025, u65-69 0.075, u70-74 0.125, u75-79 0.075, u80-84 0.050, u85-89 0.188, u90-94 0.025, u95-99 0.012, u100 0.062.
Change point: tokens start rising at u66-70 and climb to a peak at u88-89 (feed 1473/1528, persample 1609/1498); own-invalid first spikes at u69-70 (0.19), is mixed 0.0-0.25 over u70-84, clear peak u85-89 (0.125, 0.125, 0.125, 0.25, 0.375); cut-off replies appear in u70-89 (0.8-2.3 %) and vanish from u90. Everything turns back at u90. It is a hump (u66-89), recovered: last 5 own-invalid 0.013, reward +0.175, tokens 1195 feed / ~1380 persample.

Five INVALID own replies after the hump (u90-100, all own-invalid games of that range; last own reply of the game from the completions):
1. u90 (round 11): 'duplicate action: walk listed twice'. Not cut, 9.3k chars; boxed \boxed{walk=-1 walk=-2 jump=left} (two walks, no shot).
2. u91 (round 22): 'no shot: exactly one weapon action required'. Not cut; boxed a move with no bazooka/grenade (reply rambles, a stray CJK token).
3. u93 (round 3): 'reply cut off by the output cap'. CUT at the 4096-token cap, no \boxed: ends in an endless run of the digit 8 (repeated text).
4. u95 (round 21): 'a grenade needs fuse=<1..5>'. Not cut; \boxed{grenade angle=75 power=100 walk=-1}, fuse missing though the prose said fuse=1.
5. u100 (round 22): 'no \boxed{} answer'. Not cut; final line malformed '\boxed walk=-1 bazooka angle=60 power=100}' (opening brace missing).
In the hump u85-89, 12 of 17 own-invalid games were 'cut off by the output cap'; by u90-100 only 1 of 5 is a cut, the rest are malformed moves.

## Conclusion
Invalid/token drift = a hump (u66-89) that recovered by u90. Maps unchanged by the wrap; the passive / off-map / cap-game behavior beginning ~u62 is a learned policy change that persisted to the end (not noise: hit 0.15 -> 0.02 over 40 updates), and not a map artifact.
