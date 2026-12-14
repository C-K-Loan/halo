"""Custom maps (crater/custom_map.py): round trip with sim.new_match (incl. kind="cells"), terrain forms, validation, describe/to_position. CPU only."""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from crater import custom_map as cm
from crater.sim import W, new_match, wind_for


def test_round_trip_with_new_match_all_kinds_and_cells():
    for seed in list(range(1, 25)) + [9001, 31337]:
        for kind in (None, "cells"):
            s = new_match(seed, kind=kind)
            spec = json.loads(json.dumps(cm.to_spec(s, name=f"m{seed}")))          # survives JSON
            v = cm.validate(spec)
            assert v["ok"], (seed, kind, v)
            assert cm.from_spec(spec).to_dict() == s.to_dict(), (seed, kind)
    s = new_match(5, kind="cells")
    assert cm.from_spec(cm.to_spec(s)).kind == "cells"


def test_render_and_oracle_identical_after_round_trip():
    from crater.maps_report import sample
    from crater.oracle import best_action
    from crater.tags import tags
    for seed, kind in ((3, None), (7, "cells")):
        s = new_match(seed, kind=kind)
        c = cm.from_spec(cm.to_spec(s))
        b1, a1 = best_action(s)
        b2, a2 = best_action(c)
        assert (b1, a1) == (b2, a2)
        assert sample(s, tags(s, a1, b1)) == sample(c, tags(c, a2, b2))
    pos = cm.to_position(cm.to_spec(new_match(3)))
    assert {"id", "state", "best", "oracle", "tags", "flags", "sample"} <= set(pos) and pos["id"] == "custom:map"
    assert pos["sample"]["heights"] == new_match(3).heights


def test_terrain_forms_expand_to_the_same_list():
    full = [5] * 40 + [20] * 40 + [0] * 5 + [9] * 35
    forms = [full, {"rle": [[5, 40], [20, 40], [0, 5], [9, 35]]},
             {"segments": [{"from": 0, "to": 39, "h": 5}, {"from": 40, "to": 79, "h": 20}, {"from": 80, "to": 84, "h": 0}, {"from": 85, "to": 119, "h": 9}]}]
    assert all(cm.expand_terrain(f) == full for f in forms)
    pts = cm.expand_terrain({"points": [[0, 10], [100, 20]]})
    assert len(pts) == W and pts[0] == 10 and pts[50] == 15 and pts[119] == 20


def _ok_spec(**kw):
    s = {"name": "duel", "terrain": {"rle": [[10, 60], [14, 60]]}, "worms": [{"team": 0, "x": 20}, {"team": 0, "x": 40}, {"team": 1, "x": 80}, {"team": 1, "x": 100}],
         "objects": {"barrels": [60], "mines": [30], "crates": [70]}, "wind": 4}
    s.update(kw)
    return s


def test_valid_spec_builds_and_wind_is_realised():
    spec = _ok_spec()
    assert cm.validate(spec)["ok"]
    s = cm.from_spec(spec)
    assert s.wind == 4 and wind_for(s.seed, 0) == 4 and s.seed >= cm.CUSTOM_SEED_BASE
    assert [w.id for w in s.worms] == ["A1", "A2", "B1", "B2"] and s.kind == "custom" and s.ammo[0]["grenade"] > 0
    assert cm.from_spec(spec).to_dict() == s.to_dict()                                   # deterministic
    d = cm.describe(spec)
    assert d["wind"] == 4 and d["worms"] == {"A": 2, "B": 2} and d["objects"]["barrels"] == 1 and d["flags"] and not d["enclosed"]


def test_invalid_specs_are_rejected_with_messages():
    base = _ok_spec()
    def bad(mut, needle):
        sp = copy.deepcopy(base)
        mut(sp)
        v = cm.validate(sp)
        assert not v["ok"] and any(needle in p for p in v["problems"]), (needle, v)
        try:
            cm.from_spec(sp)
            assert False, "from_spec accepted an invalid spec"
        except ValueError:
            pass
    bad(lambda s: s.update(name="bad/name"), "name")
    bad(lambda s: s.update(wind=11), "wind")
    bad(lambda s: s.update(terrain=[5] * 119), "terrain")
    bad(lambda s: s.update(terrain=[70] * W), "terrain")
    bad(lambda s: s.update(width=100), "width")
    bad(lambda s: s["worms"].__setitem__(slice(None), [w for w in s["worms"] if w["team"] == 0]), "no worm")
    bad(lambda s: s["worms"][0].update(x=200), "outside")
    bad(lambda s: s["worms"][1].update(x=20), "share a column")
    bad(lambda s: s.update(terrain={"rle": [[10, 18], [0, 5], [10, 97]]}), "water")           # worm at x=20 now stands in water
    bad(lambda s: s["objects"].update(barrels=[20]), "worm")
    bad(lambda s: s["objects"].update(mines=[21]), "mine")
    bad(lambda s: s["objects"].update(barrels=[60], mines=[60]), "overlaps")
    bad(lambda s: s["worms"][0].update(hp=0), "hp")
    bad(lambda s: s.update(kind="cells"), "no wall")
    bad(lambda s: s.update(weapon_set="W9"), "weapon_set")
    bad(lambda s: s.update(seed=7, wind=wind_for(7, 0) + 1 if wind_for(7, 0) < 10 else wind_for(7, 0) - 1), "does not match")
    assert not cm.validate(base, existing_names=["duel"])["ok"] and cm.validate(base, existing_names=["other"])["ok"]
    assert not cm.validate("nope")["ok"]
