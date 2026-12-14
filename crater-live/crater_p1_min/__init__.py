"""crater_p1_min: MINIMAL-CHANGE variant of the P1 self-play env (T4d). Thin: subclasses crater_p1 (which stays byte-identical); only the final reward differs, by exactly two changes.
Importing needs no Halo/torch (core only); crater_p1_min.halo_env is the Halo adapter (env type `crater_p1_min`, NOT yet in halo-image/registry.py: see results/t4d_plan.md).

REWARD (own seat), per finished game = the ORIGINAL crater_p1 reward (spiral scale), plus:
  (1) round cap with EQUAL hp ("cap_draw"): -0.5 for each seat (engine pays 0). Round cap with UNEQUAL hp ("cap"): unchanged: the engine already counts the hp leader as winner (+1 / -1).
      Double kill (both die the same round): unchanged, 0 each.
  (2) - 0.2 * (share of the learner's shots that left the map: bazooka off map, grenade off map or ending over water), on every game that ends WITHOUT an invalid move. Zero shots: no term.
  Own-invalid -1.5 / opponent-invalid +0.5 / both invalid -1.5: unchanged, no off-map term (shares still logged).
"""
