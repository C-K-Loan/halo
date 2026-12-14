"""CPU tests of crater_q.halo_env with a FAKE grader (no model, API, GPU). Runs under pytest or `python3 this_file.py`
(no pytest, torch or transformers needed: Halo's pure environment modules are loaded without halo/__init__)."""
import json, os, sys, tempfile, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    import halo.environments.environment_base  # noqa: F401
except Exception:                                  # no torch here
    import importlib.util
    from unittest import mock
    for k in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]: del sys.modules[k]
    _h = types.ModuleType("halo"); _h.__path__ = [os.path.join(ROOT, "..", "halo-private", "halo")]
    sys.modules["halo"] = _h
    import importlib.abc, importlib.machinery
    _MISSING = tuple(m for m in ("transformers", "torch", "httpx", "openai", "numpy", "jinja2", "pydantic", "yaml", "ray")
                     if importlib.util.find_spec(m) is None)

    class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):       # any submodule of a missing package -> MagicMock
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in _MISSING:
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
        def create_module(self, spec):
            m = mock.MagicMock(); m.__path__ = []; m.__name__ = spec.name; m.__spec__ = spec; return m
        def exec_module(self, module): pass
    sys.meta_path.insert(0, _Stub())
# Load crater_q.halo_env WITHOUT running crater_q/__init__ (its engine guard needs golden.json and the real engine): a bare
# package shell with the real directory as __path__; the grader is a fake injected into sys.modules.
_pkg = types.ModuleType("crater_q"); _pkg.__path__ = [os.path.join(ROOT, "crater_q")]; sys.modules["crater_q"] = _pkg
import crater_q.halo_env as H

CALLS = []


def fake_grade(row, reply):
    CALLS.append((row, reply))
    if reply == "BOOM": raise RuntimeError("boom")
    if reply == "BAD": return {"reward": 7.0, "parsed": True, "reason": "x"}
    ok = "\\boxed{" + str(row["answer"]) + "}" in reply
    return {"reward": 1.0 if ok else 0.0, "parsed": "\\boxed{" in reply, "reason": "ok" if ok else "wrong"}


def install_fake():
    g = types.ModuleType("crater_q.grader"); g.grade = fake_grade
    sys.modules["crater_q.grader"] = g; CALLS.clear()


def row(i, fam, ans="x=5", **kw):
    r = {"id": f"q{i}", "family": fam, "prompt": f"question {i}", "answer": ans,
         "scene": json.dumps({"map_seed": 50100000 + i}), "tol": json.dumps({"x": 1}), "map_seed": 50100000 + i}
    r.update(kw); return r


def play(env, r, reply, finish="stop"):
    ctx = {k: v for k, v in r.items() if k != "prompt"}
    ids, _ = env.reset([r["prompt"]], [ctx])
    st = env.step(ids, [reply], [{**ctx, "finish_reason": finish}])[0]
    return st.trajectory, env.rollout_metrics(st.trajectory)


def test_reward_and_flags():
    install_fake(); env = H.CraterQEnvironment()
    t, m = play(env, row(1, "shot"), "so \\boxed{x=5}")
    assert t.total_reward == 1.0 and t.done and not t.truncated and t.num_turns == 1
    assert m["outcome/solve_rate"] == 1.0 and m["outcome/parsed"] == 1.0 and m["outcome/cut"] == 0.0
    t, m = play(env, row(2, "shot"), "so \\boxed{x=6}")
    assert t.total_reward == 0.0 and m["outcome/correct"] == 0.0 and m["outcome/parsed"] == 1.0 and not t.episode_invalid
    t, m = play(env, row(3, "shot"), "no box here")
    assert t.total_reward == 0.0 and m["outcome/parsed"] == 0.0


def test_cut_reply_is_zero_even_with_correct_box_and_skips_grader():
    install_fake(); env = H.CraterQEnvironment()
    t, m = play(env, row(1, "shot"), "\\boxed{x=5} and then it loops", finish="length")
    assert t.total_reward == 0.0 and t.truncated and not t.episode_invalid and not CALLS
    assert m["outcome/cut"] == 1.0 and m["outcome/parsed"] == 0.0 and m["outcome/correct"] == 0.0
    t, m = play(env, row(1, "shot"), "x", finish="abort")
    assert m["outcome/cut"] == 1.0


def test_per_family_logging_and_slices():
    install_fake(); env = H.CraterQEnvironment()
    _, a = play(env, row(1, "shot landing"), "\\boxed{x=5}")
    _, b = play(env, row(2, "dmg/both", band="hard"), "\\boxed{x=9}")
    assert a["outcome/correct_shot_landing"] == 1.0 and "outcome/correct_dmg_both" not in a
    assert b["outcome/correct_dmg_both"] == 0.0 and b["outcome/parsed_dmg_both"] == 1.0
    ids, _ = env.reset(["p"], [{"family": "shot landing", "answer": "1", "band": "hard"}])
    sl = env._trajectories[ids[0]].info["slices"]
    assert sl == {"family": "shot_landing", "band": "hard"}


def test_rebound_rows_logged_separately():
    install_fake(); env = H.CraterQEnvironment()
    _, a = play(env, row(1, "shot_landing", tol=json.dumps({"within": 3, "rebound": True})), "\\boxed{x=5}")
    _, b = play(env, row(2, "shot_landing", tol=json.dumps({"within": 1})), "\\boxed{x=5}")
    assert a["outcome/correct_rebound"] == 1.0 and a["outcome/correct_shot_landing_rebound"] == 1.0 and a["outcome/correct_shot_landing"] == 1.0
    assert "outcome/correct_rebound" not in b and "outcome/correct_shot_landing_rebound" not in b


def test_per_group_solve_rate_every_update():
    install_fake(); env = H.CraterQEnvironment()
    _, a = play(env, row(1, "shot_landing", band="hard", tol=json.dumps({"within": 3, "rebound": True})), "\\boxed{x=5}")
    _, b = play(env, row(2, "damage", band="easy"), "\\boxed{x=9}")
    _, c = play(env, row(3, "damage"), "\\boxed{x=5}")       # no band: no group key
    assert a["outcome/correct_group_shot_landing_hard"] == 1.0 and a["outcome/correct_rebound"] == 1.0
    assert b["outcome/correct_group_damage_easy"] == 0.0 and b["outcome/parsed_group_damage_easy"] == 1.0
    assert not [k for k in c if "group_" in k]
    assert "band" in H.CONTEXT_FIELDS


def test_t6_on_v2_halo_ready_file_and_default_path():
    import hashlib, collections
    d = os.path.join(ROOT, "results", "crater_q_dataset_v2")
    assert H.DEFAULT_TRAIN.endswith("crater_q_dataset_v2/train.jsonl") and H.DEFAULT_TRAIN_HALO.endswith("crater_q_dataset_v2/train.halo.jsonl")
    pins = json.load(open(os.path.join(d, "halo_ready.json")))
    for n in ("train.jsonl", "heldout.jsonl", "train.halo.jsonl", "heldout.halo.jsonl"):
        assert hashlib.sha256(open(os.path.join(d, n), "rb").read()).hexdigest() == pins[n]["sha256"], n
    assert pins["train.jsonl"]["sha256"].startswith("75b9d8699119") and pins["heldout.jsonl"]["sha256"].startswith("d1efaab45782")
    rows = [json.loads(l) for l in open(os.path.join(d, "train.halo.jsonl"))]
    src = [json.loads(l) for l in open(os.path.join(d, "train.jsonl"))]
    assert len(rows) == 6400 and [r["id"] for r in rows] == [r["id"] for r in src]
    types_ = collections.defaultdict(set)
    for r in rows:
        for k, v in r.items(): types_[k].add(type(v).__name__)
    assert all(len(v) == 1 for v in types_.values()), dict(types_)                 # one Arrow type per column (no dict/str mixes)
    assert collections.Counter(r["family"] for r in rows) == {"shot_landing": 2240, "damage": 1536, "move_outcome": 1216, "hit_column": 832, "reach_column": 576}
    for r, o in zip(rows[:200], src[:200]):                                         # round trip: strings decode to the original objects
        assert json.loads(r["scene"]) == o["scene"] and json.loads(r["tol"]) == o["tol"] and json.loads(r["params"]) == o["params"] and r["band"] == o["band"] and r["prompt"] == o["prompt"]
    v1 = os.path.join(ROOT, "results", "crater_q_dataset_v1")
    assert not any(f.endswith(".halo.jsonl") for f in os.listdir(v1))               # v1 untouched


def test_question_keep_bands_flag_default_off_and_unkept_rows_invalid():
    install_fake(); env = H.CraterQEnvironment(); assert env.keep_groups is None                  # default OFF: nothing changes
    _, a = play(env, row(1, "shot_landing", band="easy"), "\\boxed{x=5}"); assert a["outcome/correct"] == 1.0
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "k.json"); json.dump({"kept": {"shot_landing/easy": "signal"}}, open(p, "w"))
        env = H.CraterQEnvironment(question_keep_bands=p); assert env.keep_groups == {"shot_landing/easy"}
        _, ok = play(env, row(2, "shot_landing", band="easy"), "\\boxed{x=5}"); assert ok["outcome/correct"] == 1.0
        t, bad = play(env, row(3, "damage", band="easy"), "\\boxed{x=5}"); assert bad["outcome/grader_error"] == 1.0 and bad["outcome/correct"] == 0.0 and t.info["crater_q_stats"]["reason"].startswith("row outside")
        _, rb = play(env, row(4, "shot_landing", band="hard", tol=json.dumps({"rebound": True, "within": 3})), "\\boxed{x=5}"); assert rb["outcome/grader_error"] == 1.0     # rebound not kept


def test_row_passed_to_grader_has_prompt_decoded_scene_tol():
    install_fake(); env = H.CraterQEnvironment()
    play(env, row(4, "shot"), "\\boxed{x=5}")
    r, reply = CALLS[-1]
    assert r["prompt"] == "question 4" and r["scene"] == {"map_seed": 50100004} and r["tol"] == {"x": 1}
    assert r["family"] == "shot" and r["id"] == "q4" and r["map_seed"] == 50100004 and r["answer"] == "x=5"
    install_fake()
    play(env, row(5, "goal", ans=json.dumps({"col": 3})), "\\boxed{x}")
    assert CALLS[-1][0]["answer"] == {"col": 3}


def test_grader_error_and_bad_reward_are_invalid_not_wrong():
    install_fake(); env = H.CraterQEnvironment()
    for bad in ("BOOM", "BAD"):
        t, m = play(env, row(1, "shot"), bad)
        assert t.episode_invalid and t.total_reward == 0.0 and m["outcome/grader_error"] == 1.0
        assert m["outcome/correct"] == 0.0


def test_group_handling_valid_mask_and_degenerate_spread():
    """The Halo trainer groups by position (num_generations consecutive episodes); the env must leave every
    episode a plain 0/1 reward, an invalid one flagged, so valid-mask baselines work. Check on a hand group of 8."""
    install_fake(); env = H.CraterQEnvironment(); r = row(1, "shot")
    replies = ["\\boxed{x=5}"] * 3 + ["\\boxed{x=0}"] * 3 + ["BOOM", "cut"]
    outs = [play(env, r, rep, finish="length" if rep == "cut" else "stop")[0] for rep in replies]
    rewards = [t.total_reward for t in outs]
    assert rewards == [1.0] * 3 + [0.0] * 5
    assert [t.episode_invalid for t in outs] == [False] * 6 + [True, False]
    valid = [r_ for r_, t in zip(rewards, outs) if not t.episode_invalid]
    mean = sum(valid) / len(valid); sd = (sum((v - mean) ** 2 for v in valid) / (len(valid) - 1)) ** 0.5
    assert abs(mean - 3 / 7) < 1e-9 and sd > 0                       # std over the valid members only (Halo's rule)
    # an all-wrong group has zero spread -> Halo's degenerate_group_mask drops it (drop_degenerate_groups: true)
    wrong = [play(env, r, "\\boxed{x=0}")[0].total_reward for _ in range(8)]
    assert max(wrong) - min(wrong) == 0.0


def test_max_turns_must_be_one_and_defaults():
    install_fake()
    env = H.CraterQEnvironment(max_turns=1)
    assert env.max_turns == 1 and env.requires_answer and env.system_prompt == H.DEFAULT_SYSTEM_PROMPT
    try: H.CraterQEnvironment(max_turns=2)
    except ValueError: pass
    else: raise AssertionError("max_turns 2 accepted")
    ids, steps = env.reset(["p"], [{"answer": "1", "family": "f"}])
    assert [m["role"] for m in steps[0].observation] == ["system", "user"]
    assert H.CraterQEnvironment(system_prompt=None).system_prompt is None


def test_dataset_loader_and_halo_ready_rows():
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "t.jsonl"), os.path.join(d, "h.jsonl")
        rows = [row(1, "a", scene={"k": [1, 2]}, tol={"x": 1}), row(2, "b", ans="x=7")]
        open(src, "w").write("".join(json.dumps(r) + "\n" for r in rows))
        assert len(H.load_question_rows(src)) == 2 and H.write_halo_jsonl(src, dst) == 2
        out = [json.loads(l) for l in open(dst)]
        assert all(isinstance(o[k], str) for o in out for k in ("scene", "tol", "answer"))
        assert json.loads(out[0]["scene"]) == {"k": [1, 2]}
        bad = os.path.join(d, "bad.jsonl")
        open(bad, "w").write(json.dumps({"id": "z"}) + "\n")
        try: H.load_question_rows(bad)
        except ValueError: pass
        else: raise AssertionError("missing keys accepted")
        open(bad, "w").write(json.dumps(rows[0]) + "\n" + json.dumps(rows[0]) + "\n")
        try: H.load_question_rows(bad)
        except ValueError: pass
        else: raise AssertionError("duplicate id accepted")


def _render_base_template(messages):
    """Pure-python mirror of crater15.base_wrapper.CHAT_TEMPLATE_JINJA (no jinja2 here): user -> content + SEP, assistant -> content + EOS,
    every other role (system) is DROPPED by the template. Checked against the template string below."""
    sys.path.insert(0, ROOT)
    from crater15 import base_wrapper as W
    t = W.CHAT_TEMPLATE_JINJA
    assert "m['role'] == 'user'" in t and "m['role'] == 'assistant'" in t and "system" not in t     # the template has no system branch
    return "".join(m["content"] + (W.SEP if m["role"] == "user" else W.EOS_TEXT if m["role"] == "assistant" else "") for m in messages
                   if m["role"] in ("user", "assistant"))


def test_prompt_wrapper_base_matches_sft_wrapper():
    install_fake()
    sys.path.insert(0, ROOT)
    from crater15 import base_wrapper as W
    env = H.CraterQEnvironment(prompt_wrapper="base")
    r = row(1, "shot_landing")
    ids, steps = env.reset([r["prompt"]], [{k: v for k, v in r.items() if k != "prompt"}])
    msgs = steps[0].observation
    assert [m["role"] for m in msgs] == ["user"], msgs                       # no system turn: the template would drop it
    text = _render_base_template(msgs)
    assert text == W.build_prompt_text(H.DEFAULT_SYSTEM_PROMPT + "\n\n" + r["prompt"]), text   # = what the SFT/self-play format builds
    assert text.endswith("\n\nReply:\n")
    # the default wrapper keeps the old chat form (system + user) and the old default
    env0 = H.CraterQEnvironment()
    assert env0.prompt_wrapper == "none"
    _, s0 = env0.reset([r["prompt"]], [{k: v for k, v in r.items() if k != "prompt"}])
    assert [m["role"] for m in s0[0].observation] == ["system", "user"]
    assert "Reply:" not in _render_base_template(s0[0].observation)[:-len(W.SEP)]
    # system_prompt None + base: question only; grading still sees the stored question, not the folded text
    envn = H.CraterQEnvironment(prompt_wrapper="base", system_prompt=None)
    _, sn = envn.reset([r["prompt"]], [{k: v for k, v in r.items() if k != "prompt"}])
    assert sn[0].observation[0]["content"] == r["prompt"]
    tr, _ = play(env, r, "\\boxed{x=5}")
    assert tr.info["q_prompt"] == r["prompt"] and CALLS[-1][0]["prompt"] == r["prompt"]
    try: H.CraterQEnvironment(prompt_wrapper="chatml")
    except ValueError: pass
    else: raise AssertionError("unknown prompt_wrapper accepted")


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); n += 1; print("ok", name)
    print(n, "passed")
