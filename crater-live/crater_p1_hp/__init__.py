"""crater_p1_hp: HP-SHAPED variant of the P1 self-play env (T4c). Thin: subclasses crater_p1 (which stays byte-identical); only the final reward differs.
Importing needs no Halo/torch (core only); crater_p1_hp.halo_env is the Halo adapter (env type `crater_p1_hp`, NOT yet in halo-image/registry.py: see results/t4c_plan.md).

REWARD (own seat), per finished game, H(x) = final hp of worm x clamped at 0 (net: crate heals count), s = 0.5 * (enemy_hp_lost - own_hp_lost) / 100 = 0.5 * (H_own - H_enemy) / 100
(own_hp_lost = 100 - H_own includes self-damage and fall damage; zero-sum between the seats; |s| <= 0.5):
  * ends WITH an invalid move (invalid / double_invalid): UNCHANGED, no shaping: offender -1.5, other +0.5, both invalid -1.5.
  * kill (one worm dead): win +1 / loss -1, PLUS s.   (a win with 20 hp left: +1 + 0.5*(20-0)/100 = 1.10; its loser -1.10)
  * round cap, one worm ahead on hp ("cap"): NO winner term, reward = s.
  * round cap, equal hp ("cap_draw"): draw penalty -0.5 for each seat (s is 0 there).
  * DOUBLE KILL (both die the same round, "double_kill"): both worms have H = 0, so s == 0; reward -0.25 each a draw is punished too, but less than the passive equal-hp round-cap draw -0.5).
  * (final, replaces 352/354): OPPONENT-invalid end: reward = max(0, 0.5*net_health/100) ONLY (no +0.5 base, no shot terms, no penalties); OWN-invalid and both-invalid stay terminal only (-1.5).
"""
