"""Judge runner: fixed seeded sample, resumable batches, verdict recording (fake judge, no network)."""
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from crater import judge


def fake_items(n, player="p"):
    return [{"id": f"m:{k}", "player": player, "applies": {"corrects_after_miss": False, "notices_own_risk": True}, "text": f"t{k}"} for k in range(n)]


def test_sample_is_fixed_seeded_and_capped(tmp_path=None):
    d = tempfile.mkdtemp(); judge.SAMPLES = d; judge.OUT = d
    its = fake_items(100)
    a = judge.sample("p", 72, its=its); assert len(a) == 72 and a == sorted(a)
    os.remove(os.path.join(d, "p.json")); b = judge.sample("p", 72, its=its); assert a == b            # same rule, same ids
    assert judge.sample("q", 72, its=fake_items(30, "q")) == sorted(i["id"] for i in fake_items(30, "q"))   # fewer than N: all of them


def test_run_records_and_resumes():
    d = tempfile.mkdtemp(); judge.SAMPLES = d; judge.OUT = d
    its = fake_items(25); judge.items = lambda: its
    def ask(model, batch):
        return json.dumps([{"id": i["id"], "accounts_for_wind": True, "grounded_facts": True, "corrects_after_miss": True,
                            "target_justified": False, "notices_own_risk": True} for i in batch])
    r = judge.run("p", 72, batch=10, ask=ask)
    assert r["sample"] == 25 and r["calls"] == 6 and r["recorded"]["judge-haiku"] == 25
    v = json.load(open(os.path.join(d, "judge-haiku.v3.json")))
    assert v["m:0"]["corrects_after_miss"] is None and v["m:0"]["notices_own_risk"] is True     # 'applies' decides the nulls
    r2 = judge.run("p", 72, batch=10, ask=ask); assert r2["calls"] == 0                         # resumable: nothing left
