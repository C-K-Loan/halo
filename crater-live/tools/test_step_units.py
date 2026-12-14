""" CPU test of the step unit. Run: python3 tools/test_step_units.py
Halo counts OPTIMIZER STEPS; our update = one collection (self-play: 128 moves trained num_iterations=2 times)."""
import os, re, sys, glob
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import yaml, step_units as SU
CFG = os.path.join(os.path.dirname(HERE), "results", "configs"); HALO = (lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(os.path.dirname(HERE), "..", "halo-private"))
L = lambda n: yaml.safe_load(open(os.path.join(CFG, n)))


def test_simulation_the_blocker_numbers():
    old = SU.simulate(100, 16, 2, 16); assert old["collections"] == 50 and old["optimizer_steps"] == 100 and old["micro_steps"] == 1600 and old["stamps"][:3] == [0, 2, 4]    # max_steps 100 = 50 collections = 6,400 moves
    new = SU.simulate(200, 16, 2, 16); assert new["collections"] == 100 and new["collections"] * 128 == 12800 and new["stamps"][-1] == 198
    q = SU.simulate(100, 16, 1, 16); assert q["collections"] == 100 and q["stamps"] == list(range(100))                                          # T6: steps == updates
    assert SU.simulate(4, 16, 2, 16)["collections"] == 2 and SU.simulate(2, 16, 2, 16)["collections"] == 1                                       # the mini lineage / S4 'max_steps 2' was ONE update


def test_real_configs_are_100_updates():
    for n in ("T4_selfplay.yaml", "T8_selfplay.yaml"):
        c = L(n); assert SU.steps_per_collection(c) == 2 and c["max_steps"] == 200 and SU.simulate(c["max_steps"], c["steps_per_generation"], c["num_iterations"], c["gradient_accumulation_steps"])["collections"] == 100, n
        assert c["save_steps"] == 20 and c["full_state_every"] == 20 and c["full_state_at_steps"] == [200] and c["log_phase_times"] is True and SU.check_rl(c, n) == [], SU.check_rl(c, n)
    c = L("question_stage_T6.yaml"); assert SU.steps_per_collection(c) == 1 and c["max_steps"] == 100 and c["save_steps"] == 10 and c["full_state_at_steps"] == [100] and SU.check_rl(c, "T6") == [], SU.check_rl(c, "T6")


def test_preflight_assertions_catch_the_mismatch():
    c = dict(L("T4_selfplay.yaml")); c.update(max_steps=100, save_steps=10, full_state_every=10, full_state_at_steps=[100]); bad = " | ".join(SU.check_rl(c, "T4")); assert "max_steps 100 != 100 updates x 2" in bad, bad
    c = dict(L("T4_selfplay.yaml")); c["full_state_every"] = 5; assert any("mid-collection" in b for b in SU.check_rl(c, "T4"))
    c = dict(L("T4_selfplay.yaml")); c["log_phase_times"] = False; assert any("log_phase_times" in b for b in SU.check_rl(c, "T4"))
    c = dict(L("question_stage_T6.yaml")); c["max_steps"] = 200; assert SU.check_rl(c, "T6")
    c = dict(L("T4_selfplay.yaml")); c["gradient_accumulation_steps"] = 12; assert any("straddle" in b for b in SU.check_rl(c, "T4"))


def test_mini_overrides_are_whole_updates():
    t = open(os.path.join(CFG, "lineage_queue_minilineage.yaml")).read()
    for st, cfgname in (("T4_selfplay", "T4_selfplay.yaml"),):   # T6/T8 dropped from the mini lineage
        sets = dict(re.findall(r"--set (\w+)=(\S+)", re.search(r"name: %s\n.*?(?=\n  - name|\Z)" % st, t, re.S).group(0)))
        c = dict(L(cfgname)); k0 = SU.steps_per_collection(c)
        c["gradient_accumulation_steps"] = int(sets.get("gradient_accumulation_steps", c["gradient_accumulation_steps"])); c["steps_per_generation"] = int(sets.get("steps_per_generation", c["steps_per_generation"]))
        k = SU.steps_per_collection(c); assert int(sets["max_steps"]) == 2 * k, (st, sets)                      # 2 updates
        for key in ("save_steps", "full_state_every"): assert int(sets[key]) % k == 0, (st, key)
    s = open(os.path.join(HERE, "smoke_bench.py")).read()
    assert "max_steps=4 --set save_steps=4 --set 'full_state_at_steps=[4]'" in s and "max_steps=8" in s and "checkpoint-4" in s       # S4 = 2 updates, S5 = update 2 -> 4


def test_halo_cadence_sources():   # the two source lines the counter rests on
    on = open(os.path.join(HALO, "halo/trainers/grpo/on_policy.py")).read(); assert "generate_every = self.args.steps_per_generation * self.num_iterations" in on and "repeat_count=self.num_iterations * self.args.steps_per_generation" in on
    cb = open(os.path.join(HALO, "halo/callbacks/full_state_checkpoint.py")).read(); assert "state.global_step" in cb
    assert "global_step % self.async_config.sync_weights_every_n_steps" in open(os.path.join(HALO, "halo/trainers/grpo/environmental/async_rollouts.py")).read()
    g = open(os.path.join(HALO, "halo/configs/grpo.py")).read(); assert re.search(r"class PhaseTimerArguments:.*?log_phase_times: bool", g, re.S)
    e = open(os.path.join(HALO, "halo/configs/grpo_environmental.py")).read(); assert re.search(r"class AsyncRolloutConfig\(.*?PhaseTimerArguments,", e, re.S)   # the yaml key parses (inherited)


if __name__ == "__main__":
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_") and callable(f): f(); n += 1; print("ok", k)
    print(n, "passed")
