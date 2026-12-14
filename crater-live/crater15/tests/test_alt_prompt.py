"""Alternating prompt + wording. Run: python3 crater15/tests/test_alt_prompt.py (CPU only)."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from crater15 import par_sim as P, parse, prompt as Pr, wording as S, alt_wording as A, alt_prompt as AP, alt_sim as AS, base_wrapper as BW
from crater15.alt_config import CFG, first_mover_for


def mv(g, text):
    p = parse.parse_reply(g.view(g.mover()), "\\boxed{" + text + "}", grammar="compact"); assert not p["invalid"], p; return g.step_turn(p)


def game(first=0):
    g = AS.AltGame(50100000, first=first); return g


def test_rules_text_differs_only_where_the_timing_differs():
    sim_r, alt_r = S.RULES_FULL, A.RULES_FULL
    assert "at the same time" not in alt_r and "collide" not in alt_r.lower() and "step 1" not in alt_r and "both players" not in alt_r and "stops in the last free column before it." in alt_r
    for keep in ("MAP:", "- walk: walk=<n>", "- jump: jump=left", "WEAPONS", "- bazooka: angle 0-180", "OBJECTS", "- crate: a worm that lands on its column gains 25 HP", "WIN: destroy the other worm"):
        assert keep in sim_r and keep in alt_r, keep
    assert "same turn it is a draw" in alt_r and "also while a worm is moving" in alt_r
    assert len(alt_r) < len(sim_r) - 500
    assert A.ANSWER_COMPACT_SPEC.endswith("The actions run one after the other in the order written.") or "one after the other in the order written" in A.ANSWER_COMPACT_SPEC


def test_simultaneous_strings_untouched_by_import():
    assert A.SIM is S and "at the same time" in S.ROUND and "{COLLIDE_R}" in S.SHOTS_COLLIDE and S.YOUR_MOVE.endswith("(the enemy chooses at the same time):")


def test_first_mover_round_1_prompt():
    g = game(0); t, meta = AP.build_prompt(g, 0)
    assert "You move FIRST in every round." in t and "SECOND" not in t.split("Observation:")[1] and "PREVIOUS TURN" not in t and "LAST" not in t.split("Observation:")[1]
    assert t.endswith("Reason step by step, then give your move as \\boxed{...}.") and "Your move for A1:\n" in t and "(the enemy chooses" not in t
    assert not re.search(r"\{[A-Z_]+\}", t), re.findall(r"\{[A-Z_]+\}", t)
    assert meta.get("grammar") == "compact" and t.startswith(S.GAME_LINE)
    assert "AMMO bazooka=unlimited grenade=3" in t and "GROUND HEIGHT for columns 0 to 119" in t


def test_second_mover_sees_the_other_players_turn():
    g = game(0); mv(g, "walk=-3 bazooka angle=45 power=60")
    t, _ = AP.build_prompt(g, 1)
    assert "You move SECOND in every round: the enemy has already played this round." in t and "ROUND 1 of 25" in t and "PREVIOUS TURN" in t
    assert "turn of Enemy (A1)" in t and "Enemy (A1) walked -3 to x=92." in t and "Enemy (A1) fired bazooka angle 45 power 60" in t
    assert "A1 (enemy) x=92" in t and "B1 (yours) x=36" in t                                         # the state block is AFTER the enemy's turn
    assert t.count("\nROUND ") == 1 + 1                                                               # ROUND_LINE + the one history header
    mv(g, "bazooka angle=60 power=50"); t2, _ = AP.build_prompt(g, 0)
    assert "LAST 2 TURNS" in t2 and t2.index("turn of You (A1)") < t2.index("turn of Enemy (B1)") and "ROUND 2 of 25" in t2
    mv(g, "bazooka angle=60 power=50"); mv(g, "bazooka angle=60 power=50"); t3, _ = AP.build_prompt(g, 1)
    assert t3.count(", turn of ") == CFG.history_turns == 2                                          # only the last N turns


def test_seat_swap_changes_only_the_role_sentence_and_turn_order():
    a, _ = AP.build_prompt(game(0), 0); b, _ = AP.build_prompt(game(1), 0)
    assert a.replace(A.ROLE_FIRST, "<R>") == b.replace(A.ROLE_SECOND, "<R>")
    assert A.ROLE_SECOND in b and game(1).mover() == 1


def test_alt_prompt_is_shorter_and_has_no_simultaneous_phrases():
    t, _ = AP.build_prompt(game(0), 0)                                                       # round 1 against round 1 (no history on either side)
    gs = None; old = P.new_game
    from crater15 import dataset_maps as D
    P.new_game = D.forced_new_game
    try: gs = P.Game(50100000)
    finally: P.new_game = old
    s, _ = Pr.build_prompt(gs, 0, AP.P1)
    assert len(t) < len(s) - 600, (len(t), len(s))
    for bad in ("same time", "step 1", "Step 1", "collid", "both players", "chooses at the same"): assert bad not in t, bad


def test_base_wrapper_accepts_the_alt_prompt_unchanged():
    t, _ = AP.build_prompt(game(0), 0); assert BW.build_prompt_text(t).startswith(t) and BW.build_prompt_text(t).endswith(BW.SEP)


def test_balance_15_15_per_type_and_wave1_4_4():
    import json
    m = json.load(open(CFG.sim_manifest)); by = {}
    for g in m["games"]:
        by.setdefault(g["kind_id"], [0, 0])[first_mover_for(g["game"], int(g["kind_id"][1:]))] += 1
    assert len(by) == 8 and all(v == [15, 15] for v in by.values()), by
    w1 = [first_mover_for(1, n) for n in range(1, 9)]; assert w1.count(0) == w1.count(1) == 4


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); n += 1; print("ok", k)
    print(n, "tests passed")
