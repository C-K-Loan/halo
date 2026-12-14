

def test_shot_positions_deal_random_ammo_so_the_airstrike_is_not_always_there():
    from crater.shots import build
    from crater.sim import State
    pos = build(1, 200)
    in_bag = [State.from_dict(p["state"]) for p in pos]
    share = sum(s.ammo[s.team].get("airstrike", 0) > 0 for s in in_bag) / len(pos)
    assert 0.2 < share < 0.45
    assert len({tuple(sorted(s.ammo[s.team].items())) for s in in_bag}) > 10


def test_air_only_floor_scores_well_below_the_oracle_and_the_steady_bot():
    from crater.shots import _bot_rows, build, summarize
    pos = build(1, 200)
    air = summarize(_bot_rows(("AIR", pos)))["share"]
    steady = summarize(_bot_rows(("L3", pos)))["share"]
    assert air < 0.3 and air < steady + 0.05
