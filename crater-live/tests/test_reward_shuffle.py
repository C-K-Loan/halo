"""reward_mode 'shuffle': within-group permutation of the real rewards (pure function, no torch). The environment-side marker test needs halo and lives in tests/test_env_options.py."""
import importlib.util, os, random, statistics

P = os.path.join(os.path.dirname(__file__), "..", "..", "halo-private", "halo", "trainers", "grpo", "environmental", "reward_shuffle.py")
spec = importlib.util.spec_from_file_location("reward_shuffle", P); rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)


def fake(groups=64, g=16, seed=0):
    r = random.Random(seed); out = []
    for k in range(groups):
        base = r.choice([0.0, 0.2, 0.5, 0.8])
        out += [min(1.0, max(0.0, base + r.choice([0, 0, 0.05, 0.1, 0.3]) * r.choice([-1, 1]))) + 0.05 for _ in range(g)]      # validity bonus included
    return out


def corr(a, b):
    ma, mb = statistics.mean(a), statistics.mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b)); den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else 0.0


def test_multiset_group_means_and_marginal_are_unchanged():
    r = fake(); s = rs.shuffle_within_groups(r, 16, seed=3, batch_id=7)
    assert sorted(s) == sorted(r) and statistics.mean(s) == statistics.mean(r) and statistics.pstdev(s) == statistics.pstdev(r)
    for g in range(64):
        a, b = r[g * 16:(g + 1) * 16], s[g * 16:(g + 1) * 16]
        assert sorted(a) == sorted(b) and abs(sum(a) - sum(b)) < 1e-9                         # same multiset inside every group: nothing leaks across groups
    degenerate = [0.5] * 16 + [0.1, 0.9] * 8
    assert rs.shuffle_within_groups(degenerate, 16, 1, 1)[:16] == [0.5] * 16                  # all-equal groups stay all-equal (advantage 0 in both arms)


def test_link_to_the_true_reward_is_broken():
    r = fake(groups=256); s = rs.shuffle_within_groups(r, 16, seed=11, batch_id=1)
    dev = lambda x: [v - statistics.mean(x[(i // 16) * 16:(i // 16 + 1) * 16]) for i, v in enumerate(x)]    # within-group deviation = what the advantage is made of
    assert abs(corr(dev(r), dev(s))) < 0.06 and sum(1 for a, b in zip(r, s) if a == b) < 0.35 * len(r)


def test_deterministic_by_seed_batch_and_group():
    r = fake(8)
    a = rs.shuffle_within_groups(r, 16, 5, 9); b = rs.shuffle_within_groups(r, 16, 5, 9)
    assert a == b and a != rs.shuffle_within_groups(r, 16, 5, 10) and a != rs.shuffle_within_groups(r, 16, 6, 9) and a != r
    assert rs.permutation(16, 5, 9, 2) == rs.permutation(16, 5, 9, 2) != rs.permutation(16, 5, 9, 3)


def test_invalid_episodes_keep_their_reward_and_leave_the_permutation():
    r = fake(2); valid = [i % 5 != 0 for i in range(len(r))]
    s = rs.shuffle_within_groups(r, 16, 2, 2, valid)
    assert all(s[i] == r[i] for i in range(len(r)) if not valid[i])
    for g in range(2):
        idx = [i for i in range(g * 16, (g + 1) * 16) if valid[i]]
        assert sorted(s[i] for i in idx) == sorted(r[i] for i in idx)


def test_bad_group_size_is_refused():
    for args in ((fake(1), 0), ([0.1] * 10, 16)):
        try: rs.shuffle_within_groups(args[0], args[1], 0, 0); raise AssertionError("accepted")
        except ValueError: pass


def distinct(groups=256, g=16, seed=5):
    r = random.Random(seed); return [r.random() for _ in range(groups * g)]


def test_per_group_stats_identical_and_the_permutation_is_not_the_identity():
    r = distinct(); s = rs.shuffle_within_groups(r, 16, seed=1, batch_id=3)
    moved = 0
    for g in range(256):
        a, b = r[g * 16:(g + 1) * 16], s[g * 16:(g + 1) * 16]
        assert sorted(a) == sorted(b)                                                         # sorted reward list identical (exact)
        assert abs(statistics.mean(a) - statistics.mean(b)) < 1e-12 and abs(statistics.pstdev(a) - statistics.pstdev(b)) < 1e-12
        moved += a != b
    assert moved / 256 > 0.99                                                                 # distinct rewards: the group order really changes
    rep = rs.shuffle_report(r, s, 16)
    assert rep["changed_frac"] > 0.85 and rep["equal_group_frac"] == 0.0 and rep["groups"] == 256 and rep["samples"] == 4096
    flat = [0.3] * 32 + r[:32]
    rep2 = rs.shuffle_report(flat, rs.shuffle_within_groups(flat, 16, 1, 1), 16)
    assert rep2["equal_group_frac"] == 0.5 and rep2["changed_frac"] < 0.5                    # all-equal groups cannot change by construction


def test_shuffle_off_is_bit_identical_and_never_calls_the_permutation():
    recorded = [0.0, 0.55, 0.05, 1.05] * 16
    calls = []
    orig = rs.shuffle_within_groups; rs.shuffle_within_groups = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        infos = [{"episode_invalid": False, "crater_stats": {}} for _ in recorded]            # real arm: no marker
        out, rep = rs.maybe_shuffle(recorded, infos, [False] * len(recorded), 16, 7, True)
        assert out is recorded and rep is None and not calls                                   # same object: nothing rebuilt, nothing permuted
        out2, rep2 = rs.maybe_shuffle(recorded, [{rs.SHUFFLE_KEY: {"mode": "within_group", "seed": 0}}] * len(recorded), [False] * len(recorded), 16, 7, False)
        assert out2 is recorded and rep2 is None and not calls                                 # marker present but not a training batch: untouched
        out3, rep3 = rs.maybe_shuffle(recorded, [{rs.SHUFFLE_KEY: {"mode": "within_group", "seed": 0}}] * len(recorded), [False] * len(recorded), 16, 7, True)
        assert calls == [1] and sorted(out3) == sorted(recorded) and rep3["groups"] == 4.0
    finally:
        rs.shuffle_within_groups = orig


def test_config_and_env_code_path_unchanged_when_the_mode_is_off():
    import ast
    src = open(os.path.join(os.path.dirname(__file__), "..", "crater", "halo_env.py")).read(); tree = ast.parse(src)
    init = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "CraterEnvironment" for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    names = [a.arg for a in init.args.args]; defaults = dict(zip(names[len(names) - len(init.args.defaults):], [ast.literal_eval(d) for d in init.args.defaults]))
    assert defaults["reward_mode"] == "true" and defaults["reward_shuffle_seed"] == 0
    assert len([n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "reward_shuffle"]) == 1     # the marker is written in exactly one place ...
    guard = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and any(isinstance(m, ast.Constant) and m.value == "reward_shuffle" for m in ast.walk(n)))
    assert "'shuffle'" in ast.dump(guard.test) and "reward_mode" in ast.dump(guard.test)       # ... under `if self.reward_mode == "shuffle"`
    real, shuf = {"combo_weight": 0.0}, {"combo_weight": 0.0, "reward_mode": "shuffle", "reward_shuffle_seed": 0}
    assert set(shuf) - set(real) == {"reward_mode", "reward_shuffle_seed"} and all(shuf[k] == real[k] for k in real)    # the arm config differs in the reward keys only
