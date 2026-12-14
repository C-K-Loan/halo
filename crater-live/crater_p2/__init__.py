"""crater_p2: SELF-PLAY env of the NEW lineage (T5). Thin: subclasses crater_p1 (which stays byte-identical); prompt, round cap, invalid-reply handling and reward differ.
Importing needs no Halo/torch (core only); crater_p2.halo_env is the Halo adapter (env type `crater_p2`, NOT yet in halo-image/registry.py: see results/t5_plan.md).

(a) PROMPT = P2b, ONE shared template in crater_p2/prompt.py (build_prompt / to_p2b; also for data generation, SFT, eval): the P1 prompt (templates/P1.txt via crater15.prompt.build_prompt)
    with the one-line intro of results/prompts/aim-prompt-v2.txt and the P2b aiming block (crater_p2/P2b_block.txt) inserted between the ANSWER section and 'Observation:', in EVERY round's
    prompt of BOTH seats. Done by overriding P2SeatEpisode.prompt (no monkeypatching of crater15). The text is NOT changed for training: it still says "An invalid move ends the match at once"
    and the cap is rendered from the game cap (ROUND k of 15), while the training env skips invalid replies (the evaluation applies that rule strictly: invalid ends the match, same prompt).
(b) ROUND CAP 15 EVERYWHERE teacher data, SFT, self-play and evaluation of the P2b lineage; core.CAP_ROUNDS; the env refuses any other cap). Skipped rounds count toward the cap. The prompt reads the
    cap from the game (WIN line 'after 15 rounds', 'ROUND n of 15'): the rendered P2b prompt never says 25. P1 results stay on 25.
(c) REWARD per finished game (learner seat) = outcome + invalid_penalty:
      kill win / loss                      +1 / -1
      round cap, UNEQUAL hp ("cap")        +1 / -1 (the engine decides: more hp wins; no health term)
      round cap, EQUAL hp ("cap_draw")     -0.5 each
      double kill                          -0.25 each
      NO health term, NO shot terms, NO +0.5 for the opponent's invalid reply.
(d) INVALID REPLY IN TRAINING (either seat; invalid = unparsable / no box / cut at the token cap / bad value, i.e. crater15.parse says invalid): the worm SKIPS the round. Engine: the seat's
    action is {"move": 0, "order": ["walk"]} = a walk of 0 columns (par_sim.plan_of: one step with a walk, NO shot field, so no weapon, no ammo used, no explosion; rec["shots"][seat] = "no shot").
    The round still resolves for the other seat, wind/crate drop/round counter advance, the game CONTINUES. (The history shown in later prompts renders a skipped round as 'walk 0'.)
    The learner's reward adds invalid_penalty = -0.5 * n_invalid / n_replies, n_replies = the learner's replies in the game (valid + invalid), n_invalid = its invalid ones.
    THREE invalid replies IN A ROW by the learner end the game at once (that round is not played): reward = -1.5 flat (outcome -1.5, invalid_penalty recorded as 0.0 so parts sum to the reward).
    THREE in a row by the OPPONENT: DECISION (flagged): the game ends at once with NO outcome term: outcome 0.0, reward = 0.0 + the learner's own invalid_penalty (the learner is not rewarded or
    punished for the opponent's failure; no +0.5). If both reach 3 in the same round the learner's -1.5 applies. Both streaks reset on any valid reply of that seat.
    The opponent is therefore ALWAYS asked (own_ok() is always True).
(e) LOGGING (stats / p1_games.jsonl): reward_components {outcome, invalid_penalty} (sum = reward), invalid_share, n_invalid, n_replies, cap_end, cap_equal, three_in_row (None | "own" | "opp"),
    reward_end_kind; opponent replies (opp_log) and both seats' episodes as in crater_p1. Halo metrics: outcome/reward_outcome, outcome/reward_invalid, outcome/invalid_share, outcome/cap_end,
    outcome/cap_equal, outcome/three_in_row_own, outcome/three_in_row_opp.
"""
