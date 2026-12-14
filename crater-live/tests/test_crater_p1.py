"""CPU tests of crater_p1 (core + the Halo adapter) with FAKE policies: no model, API, GPU, torch or pytest needed. `python3 tests/test_crater_p1.py`.
Halo's pure environment/rollout modules are loaded from halo-private without halo/__init__ (missing heavy packages are stubbed); the REAL
episode loop (play_episode), the REAL moves_per_update (collect_until_moves/cut_rows) and the REAL persample_rows are used."""
import asyncio, glob, hashlib, json, os, random, sys, tempfile, time, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    import halo.environments.environment_base  # noqa: F401
except Exception:
    import importlib.abc, importlib.machinery, importlib.util
    from unittest import mock
    for k in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]: del sys.modules[k]
    _h = types.ModuleType("halo"); _h.__path__ = [os.path.join(ROOT, "..", "halo-private", "halo")]; sys.modules["halo"] = _h
    _MISSING = tuple(m for m in ("transformers", "torch", "httpx", "openai", "numpy", "jinja2", "pydantic", "yaml", "ray", "backoff", "aiohttp") if importlib.util.find_spec(m) is None)
    class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in _MISSING: return importlib.machinery.ModuleSpec(name, self, is_package=True)
        def create_module(self, spec):
            m = mock.MagicMock(); m.__path__ = []; m.__name__ = spec.name; m.__spec__ = spec; return m
        def exec_module(self, module): pass
    sys.meta_path.insert(0, _Stub())
from crater_p1 import _link, core
from crater_p1 import halo_env as HE
from crater15 import base_wrapper as W, parse, par_sim as P, prompt as Pr, dataset_maps as D, seed_ranges as R
from halo.environments.rollouts.episode_loop import RolloutResult, TurnGeneration, play_episode
from halo.environments.episodes.reasoning_effort import bind_episode_effort
from halo.environments.rollout_config import RolloutConfig
from halo.trainers.grpo.environmental import moves_per_update as MPU, persample_rows as PSR

RUN_SEED, TEACHER = 20261215, os.path.join(ROOT, "results", "crater15_dataset", "run", "games")


# ---- fake policies (deterministic functions of the prompt text) ----------------------------------------------------------------------
def _rng(wrapped, tag=""): return random.Random(hashlib.sha256((tag + wrapped).encode()).hexdigest())

def valid_reply(wrapped, tag=""):
    r = _rng(wrapped, tag)
    box = f"walk={r.randint(-12, 12)} jump={r.choice(['left', 'right'])} bazooka angle={r.randint(20, 170)} power={r.randint(20, 100)}"
    return f"Thinking about wind and distance...\n\\boxed{{{box}}}", "stop"

def random_policy(wrapped, meta): return valid_reply(wrapped, "p")
def invalid_policy(wrapped, meta): return "I will pass this turn.", "stop"
def cut_policy(wrapped, meta): return valid_reply(wrapped)[0], "length"
def passive_policy(wrapped, meta):                    # shoots straight up with power 1: lands on itself, both worms die (draw)
    return "\\boxed{bazooka angle=90 power=1}", "stop"

def fn_policy(own_fn, opp_fn):
    return lambda w, meta: (own_fn if meta["who"] == "own" else opp_fn)(w, meta)

def tests():
    T = []
    def t(f): T.append(f); return f

    @t
    def pins_pass_and_tamper_detected():
        assert _link.check_pins()["files"]
        with tempfile.TemporaryDirectory() as d:
            p = json.load(open(_link.PINS)); k = sorted(p["files"])[0]; p["files"][k] = "0" * 64
            f = os.path.join(d, "pins.json"); json.dump(p, open(f, "w"))
            try: _link.check_pins(f)
            except _link.PinMismatch as e: assert k in str(e)
            else: raise AssertionError("tampered pins accepted")

    @t
    def wrapper_is_prompt_plus_reply_marker():
        p = core.SeatEpisode(RUN_SEED, 0, 0).own_prompt()
        assert core.wrapped(p) == p + "\n\nReply:\n" == W.build_prompt_text(p)
        assert W.EOS_TEXT not in p and "Reply:" not in p      # the env sends the bare prompt; the chat template adds the separator

    @t
    def teacher_prompts_byte_for_byte_and_parser_parity():
        dirs = sorted(glob.glob(os.path.join(TEACHER, "T*-g*")))
        by_type = {}
        for d in dirs: by_type.setdefault(os.path.basename(d).split("-")[0], []).append(d)
        picks = [d for ds in by_type.values() for d in ds[:3]]
        n_prompts = n_replies = n_games = 0
        for d in picks:
            recs = [json.loads(l) for l in open(os.path.join(d, "calls.jsonl"))]
            if not any(r["kind"] == "match_end" and r.get("status") == "completed" for r in recs): continue
            mi = next(r for r in recs if r["kind"] == "map_info"); seed = mi["map_seed"]; n = int(os.path.basename(d)[1])
            raws = {r["call"]: r for r in recs if r["kind"] == "raw"}
            acc = {(int(r["round"]), r["seat"]): r for r in recs if r["kind"] == "parsed" and r.get("accepted")}
            if any(not r["valid"] for r in acc.values()): continue
            ep = core.SeatEpisode(RUN_SEED, 0, 0); ep.seed = seed; ep.map_type = n
            ep.game = core.new_game(seed, n)
            assert ep.game.s.heights == mi["heights"], d
            rounds = max(r for r, _ in acc)
            for rnd in range(1, rounds + 1):
                texts = {}
                for seat, L in enumerate("AB"):
                    pr = acc[(rnd, L)]; raw = raws[pr["call"]]
                    sent = raw["request"]["messages"][-1]["content"]
                    assert ep.prompt(seat) == sent, f"{d} round {rnd} seat {L}: prompt differs from the teacher prompt"
                    n_prompts += 1
                    reply = raw["response"]["choices"][0]["message"]["content"]; fin = raw["response"]["choices"][0]["finish_reason"]
                    mine = ep._parse(seat, reply, fin)
                    ref = parse.parse_reply(P.view(ep.game.s, seat), reply, fin, "compact")
                    assert mine == ref and (mine["invalid"] is None) == pr["valid"] and mine["box"] == pr["box"], (d, rnd, L)
                    n_replies += 1; texts[seat] = (reply, fin)
                r = ep.advance(*texts[0], *texts[1])         # own = seat 0 (slot 0): this replays the whole teacher game through the env state machine
                assert r["done"] == (rnd == rounds), (d, rnd)
            me = next(r for r in recs if r["kind"] == "match_end")["end"]
            assert ep.game.end["kind"] == me["kind"] and ep.game.end.get("winner") == me.get("winner"), d
            assert ep.reward == me["rewards"]["spiral"][0]
            n_games += 1
        assert n_games >= 20 and n_prompts >= 200 and n_replies >= 200, (n_games, n_prompts)
        print(f"   teacher replay: {n_games} games, {n_prompts} prompts identical, {n_replies} replies parsed identically, end/winner/reward equal")

    @t
    def seeding_equals_spiral_env_and_is_unique():
        sys.path.insert(0, os.path.join(ROOT, "tools", "gpu_smokes"))
        import halo_stubs
        S = halo_stubs.load_spiral_env()
        e = S.SpiralCraterEnvironment(selfplay_seeding=True, run_seed=RUN_SEED, max_episodes_per_update=256, episodes_per_map=2)
        allseeds, perupd = [], []
        for upd in (0, 1, 2, 57, 99):
            seeds = []
            for slot in range(0, 256, 5):
                a = e.selfplay_map({"episode_slot": slot, "update_index": upd})
                b = core.selfplay_map(RUN_SEED, upd, slot)
                assert a == b[:2], (upd, slot)
        for upd in range(100):
            seeds = [core.selfplay_map(RUN_SEED, upd, s)[0] for s in range(0, 256)]
            for g in range(128): assert seeds[2 * g] == seeds[2 * g + 1]            # the two seats of a game share the map
            maps = seeds[::2]; assert len(set(maps)) == 128                          # unique within an update
            allseeds += maps
            assert all(R.in_range(s, R.SELFPLAY) for s in maps)
        assert len(set(allseeds)) == 12800                                           # unique across 100 updates
        types = [core.selfplay_map(RUN_SEED, 0, s)[1] for s in range(0, 256, 2)]
        assert set(types) <= set(range(1, 9)) and len(set(types)) >= 6
        assert core.selfplay_map(RUN_SEED, 3, 11) == core.selfplay_map(RUN_SEED, 3, 11)
        assert core.selfplay_map(RUN_SEED + 1, 3, 11) != core.selfplay_map(RUN_SEED, 3, 11)

    @t
    def valid_starts_unique_shared_and_deterministic():
        allseeds, bad, cands = [], 0, {}
        for upd in range(100):
            for g in range(128):
                a = core.resolve_map(RUN_SEED, upd, 2 * g, valid_starts=True)
                allseeds.append(a["seed"]); bad += not a["start_ok"]; cands[a["j"]] = cands.get(a["j"], 0) + 1
                if g < 3:
                    b = core.resolve_map(RUN_SEED, upd, 2 * g + 1, valid_starts=True)
                    assert a["seed"] == b["seed"] and a["game"].s.heights == b["game"].s.heights        # the two seats share the map
                    assert not D.check_start(a["game"].s) or not a["start_ok"]
                assert R.in_range(a["seed"], R.SELFPLAY)
        assert len(set(allseeds)) == len(allseeds) == 12800, len(set(allseeds))                         # unique across 100 updates
        assert bad <= 12800 * 0.02, bad                                                                  # rare fallbacks only
        off = core.resolve_map(RUN_SEED, 3, 10, valid_starts=False)
        assert (off["seed"], off["n"]) == core.selfplay_map(RUN_SEED, 3, 10)[:2] and off["start_ok"] is None
        print(f"   valid starts: 12800 games, {len(set(allseeds))} unique seeds, start_ok False {bad}, candidates used {dict(sorted(cands.items()))}")

    @t
    def full_games_random_valid_both_seats_and_rewards():
        eps = core.run_games(random_policy, 6, update_index=0, run_seed=RUN_SEED)
        assert len(eps) == 12
        for ep in eps:
            assert ep["reward"] in (1.0, 0.0, -1.0) and ep["n_moves"] <= 25 and ep["end"] in ("kill", "cap", "cap_draw", "double_kill", "invalid", "double_invalid")
            assert ep["outcome"] in (0.0, 0.5, 1.0)
            assert ep["reward"] == {1.0: 1.0, 0.5: 0.0, 0.0: -1.0}[ep["outcome"]] or ep["end"].endswith("invalid")
            assert all(m["valid"] for m in ep["moves"]) or ep["end"] in ("invalid", "double_invalid")
        assert sum(e["reward"] == 1.0 for e in eps) + sum(e["reward"] == -1.0 for e in eps) >= 1
        a = core.run_games(random_policy, 2, 5, RUN_SEED); b = core.run_games(random_policy, 2, 5, RUN_SEED)
        assert [(e["seed"], e["reward"], e["n_moves"]) for e in a] == [(e["seed"], e["reward"], e["n_moves"]) for e in b]      # determinism
        c = core.run_games(random_policy, 2, 5, RUN_SEED, concurrency=4)
        assert [(e["seed"], e["reward"], e["n_moves"]) for e in a] == [(e["seed"], e["reward"], e["n_moves"]) for e in c]     # threads give the same games

    @t
    def invalid_reply_ends_match_minus_1_5_and_plus_0_5():
        for who, own_r, other_r in (("own", -1.5, None), ("opp", 0.5, None)):
            pol = fn_policy(invalid_policy if who == "own" else random_policy, invalid_policy if who == "opp" else random_policy)
            for ep in core.run_games(pol, 2, 0, RUN_SEED):
                assert ep["reward"] == own_r and ep["n_moves"] == 1 and ep["end"] == "invalid" and ep["outcome"] == (0.0 if who == "own" else 1.0), (who, ep["end"])
                assert ep["stats"]["invalid_side"] == who
        both = core.run_games(invalid_policy, 1, 0, RUN_SEED)
        assert all(e["reward"] == -1.5 and e["n_moves"] == 1 for e in both)           # own invalid first: -1.5, the opponent is never asked
        # both invalid in the SAME round: own valid is impossible there; engine-level check of double_invalid payoffs
        g = core.new_game(core.selfplay_map(RUN_SEED, 0, 0)[0], core.selfplay_map(RUN_SEED, 0, 0)[1])
        g.step([{"action": None, "invalid": "x"}, {"action": None, "invalid": "y"}]); assert g.end["rewards"]["spiral"] == [-1.5, -1.5]

    @t
    def cut_reply_is_invalid_even_with_a_valid_box():
        ep = core.run_games(cut_policy, 1, 0, RUN_SEED)[0]
        assert ep["reward"] == -1.5 and ep["n_moves"] == 1 and ep["stats"]["own_cut"] == 1
        ep = core.run_games(fn_policy(random_policy, cut_policy), 1, 0, RUN_SEED)[0]
        assert ep["reward"] == 0.5 and ep["stats"]["opp_cut"] == 1 and ep["stats"]["invalid_side"] == "opp"

    @t
    def draw_and_cap_rewards():
        ep = core.run_games(passive_policy, 2, 0, RUN_SEED)[0]                  # both shoot themselves: double kill = draw
        assert ep["end"] == "double_kill" and ep["reward"] == 0.0 and ep["outcome"] == 0.5
        eps = core.run_games(random_policy, 12, 0, RUN_SEED, cap=2)             # the round cap ends a game that nobody won
        capped = [e for e in eps if e["end"] in ("cap", "cap_draw")]
        assert capped and all(e["n_moves"] == 2 for e in capped), [(e["end"], e["n_moves"]) for e in eps]
        for e in capped: assert e["reward"] == (0.0 if e["end"] == "cap_draw" else (1.0 if e["outcome"] == 1.0 else -1.0))
        lens = [e["n_moves"] for e in core.run_games(random_policy, 12, 1, RUN_SEED)]
        assert max(lens) <= 25
        print("   draw (double kill) 0.0; capped at 2 rounds:", [(e["end"], e["reward"]) for e in capped][:4], "; full-cap game lengths", sorted(lens))

    @t
    def draw_payoff_table():
        g = core.new_game(*core.selfplay_map(RUN_SEED, 0, 0)[:2])
        for w in g.s.worms: w.hp = 50
        g.s.turn = 2 * (core.CAP_ROUNDS - 1)
        ok = {"action": {"weapon": "bazooka", "angle": 90, "power": 0, "order": ["shot"]}, "invalid": None}
        g.step([ok, ok])
        assert g.end is not None
        if g.end["kind"] == "cap_draw": assert g.end["rewards"]["spiral"] == [0.0, 0.0]

    @t
    def deterministic_seed_episode_rebuild():
        a = core.SeatEpisode(RUN_SEED, 4, 9); b = core.SeatEpisode(RUN_SEED, 4, 9)
        assert a.seed == b.seed and a.own_prompt() == b.own_prompt() and a.seat == 1 and a.game_id == b.game_id

    # ---- Halo adapter: the REAL play_episode loop with a fake request_turn ----------------------------------------------------------------
    def make_env(opponent=None, **kw):
        async def default_opp(prompt_text): return valid_reply(core.wrapped(prompt_text), "p")
        return HE.CraterP1SelfPlayEnvironment(run_seed=RUN_SEED, max_turns=25, opponent_fn=opponent or default_opp, **kw)

    def request_for(own_fn, seen=None):
        async def request_turn(messages, config, effort):
            assert len(messages) == 1 and messages[0]["role"] == "user", [m["role"] for m in messages]        # fresh single-message prompt every round
            if seen is not None: seen.append(messages[0]["content"])
            text, fin = own_fn(core.wrapped(messages[0]["content"]), {})
            n = max(1, len(text) // 4)
            return TurnGeneration(text=text, tool_calls=[], reasoning="", tokens=n, finish_reason=fin, token_ids=list(range(n)), token_logprobs=[-0.1] * n)
        return request_turn

    ROLL = RolloutConfig(temperature=1.0, top_p=1.0, max_tokens=4096, capture_token_ids=True)

    async def play(env, slot, upd, own_fn=lambda w, m: valid_reply(w, "p"), seen=None, ctx_extra=None):
        ctx = {"id": slot, "episode_slot": slot, "collect_block": slot // 16, "update_index": upd, **(ctx_extra or {})}
        effort = bind_episode_effort(ctx, env, max_tokens=4096)
        played = await play_episode(env, "dummy", ctx, effort, request_for(own_fn, seen), ROLL, log_prefix="t", keep_lost=lambda e: False)
        traj = played.trajectory
        return RolloutResult(prompt="dummy", trajectory=traj, episode_length=len(played.turns), total_reward=traj.total_reward, metrics=env.rollout_metrics(traj),
                             terminated_naturally=not traj.truncated, generation_tokens=played.generated)

    async def gather(cs): return await asyncio.gather(*cs)

    def run(co): return asyncio.run(asyncio.wait_for(co, 120))

    @t
    def env_episode_equals_core_episode_and_fields_logged():
        for slot in (0, 1, 6, 7):
            env = make_env(); seen = []
            res = run(play(env, slot, 3, seen=seen))
            ref = core.play_episode(random_policy, RUN_SEED, 3, slot)
            tr = res.trajectory
            assert res.total_reward == ref["reward"], (slot, res.total_reward, ref["reward"])
            assert tr.info["role"] == ref["seat"] == slot % 2 and tr.info["seed"] == ref["seed"] and tr.info["map_type"] == int(ref["map_type"][1:])
            assert tr.info["update_index"] == 3 and tr.info["game_id"] == ref["game_id"] and tr.info["outcome"] == ref["outcome"]
            moves = [m for m in tr.messages if m.role == "assistant"]
            assert len(moves) == ref["n_moves"] == len(seen) and all(m.token_ids for m in moves)
            assert all(not any(k.startswith("_") for k in tr.info) for _ in [0])      # private keys dropped at the end
            assert [m.role for m in tr.messages] == ["user", "assistant"] * ref["n_moves"] or tr.messages[-1].role == "assistant"
            assert tr.info[HE.STATS_KEY]["rounds"] == ref["n_moves"] and not tr.episode_invalid
            met = res.metrics; assert met["outcome/model_turns"] == ref["n_moves"] and met["outcome/win"] + met["outcome/loss"] + met["outcome/draw"] == 1.0
            assert abs(tr.info["reward_components"]["reward/spiral"] - ref["reward"]) < 1e-9 if "reward/spiral" in tr.info["reward_components"] else True
        print("   reward components:", tr.info["reward_components"])

    @t
    def env_invalid_own_and_opponent_and_seat_sharing():
        env = make_env()
        r = run(play(env, 4, 0, own_fn=invalid_policy))
        assert r.total_reward == -1.5 and r.episode_length == 1 and not r.trajectory.episode_invalid
        async def bad_opp(p): return "no box", "stop"
        r = run(play(make_env(bad_opp), 4, 0)); assert r.total_reward == 0.5 and r.metrics["outcome/opp_invalid_end"] == 1.0
        async def cut_opp(p): return valid_reply(core.wrapped(p))[0], "length"
        r = run(play(make_env(cut_opp), 5, 0)); assert r.total_reward == 0.5
        a, b = run(play(make_env(), 8, 2)), run(play(make_env(), 9, 2))
        assert a.trajectory.info["seed"] == b.trajectory.info["seed"] and {a.trajectory.info["role"], b.trajectory.info["role"]} == {0, 1}

    @t
    def env_opponent_failure_invalidates_episode_not_reward():
        async def boom(p): raise HE.OpponentError("server down")
        for overlap in (True, False):
            r = run(play(make_env(boom, overlap_opponent=overlap), 2, 0))
            assert r.trajectory.episode_invalid and not r.counts_toward_baseline and "opponent" in r.trajectory.info["episode_invalid_reason"], overlap
            assert r.trajectory.info["reward_components"].get("reward/spiral", 0.0) == 0.0

    @t
    def env_requires_slot_and_update_index():
        env = make_env()
        for ctx in ({"episode_slot": 0}, {"update_index": 0}):
            try: env._reset_single("x", ctx)
            except ValueError: pass
            else: raise AssertionError("missing context accepted")
        try: HE.CraterP1SelfPlayEnvironment(run_seed=1, max_turns=10, opponent_fn=lambda p: None)
        except ValueError: pass
        else: raise AssertionError("max_turns below the cap accepted")

    @t
    def moves_per_update_128_cut_rows_and_persample_fields():
        env = make_env(); upd = 11; calls = {"n": 0}
        def collect(prompts, contexts):
            calls["n"] += 1
            async def go(): return await asyncio.gather(*[play(env, c["episode_slot"], c["update_index"], ctx_extra={"collect_block": c["collect_block"]}) for c in contexts])
            return run(go())
        ctxs = [{"id": i, "update_index": upd} for i in range(16)]
        results, moves = MPU.collect_until_moves(collect, ["dummy"] * 16, ctxs, 128, 256)
        assert moves >= 128 and len(results) == 16 * calls["n"] and moves == sum(MPU.count_moves(r) for r in results)
        per_traj = [[m for m in r.trajectory.messages if m.role == "assistant" and m.token_ids] for r in results]
        kept, stats = MPU.cut_rows(per_traj, lambda m: True, 128, MPU.cut_seed(20261212, upd))
        assert sum(len(k) for k in kept) == 128 and stats.kept == 128 and stats.moves == moves
        assert len({r.trajectory.info["seed"] for r in results}) == len(results) // 2 and len({r.trajectory.info["game_id"] for r in results}) == len(results)
        # per-sample rows (Halo persample_rows.build_rl_rows) from the kept rows
        rewards = [r.total_reward for r in results]; base = sum(rewards) / len(rewards)          # whole-batch group, scale_rewards none
        ep_ids, adv, toks, cutf = [], [], [], []
        for i, rows in enumerate(kept):
            for m in rows: ep_ids.append(i); adv.append(rewards[i] - base); toks.append(len(m.token_ids)); cutf.append(False)
        rows = PSR.build_rl_rows(advantages=adv, loss_tokens=toks, episode_ids=ep_ids, rollout_results=results, rewards=rewards, cut_rows=cutf,
                                 baselines=[base] * len(results), group_size=len(results))
        assert len(rows) == 128 and len({r["sample_id"] for r in rows}) == 128 and {r["group"] for r in rows} == {0}
        need = {"seat", "seed", "map_type", "outcome", "turn", "reward", "advantage", "sample_id"}
        assert all(need <= set(r) for r in rows) and all(r["seat"] in (0, 1) for r in rows)
        assert all(0 <= r["turn"] < 25 for r in rows)                               # turn = round - 1
        print(f"   moves_per_update: {calls['n']} block(s) of 16 episodes -> {moves} moves collected, 128 kept; sample row: " +
              json.dumps({k: rows[0][k] for k in sorted(need)}))
        # the game log line (update_index etc.)
        with tempfile.TemporaryDirectory() as d:
            lp = os.path.join(d, "games.jsonl"); env2 = make_env(game_log_path=lp)
            run(gather([play(env2, s, 4) for s in range(8)]))
            L = [json.loads(l) for l in open(lp)]
            assert len(L) == 8 and all(l["update_index"] == 4 and {"seat", "seed", "map_type", "reward", "outcome", "end", "game_id"} <= set(l) for l in L)

    @t
    def opponent_reply_log_is_additive_and_resume_safe():
        """ logging the opponent's replies changes NOTHING (game log bytes, rewards, trajectories, samples identical with/without) and the extra file dedupes by (update_index, slot)."""
        def one(on, d, upd=5):
            core.OPP_LOG_ON = on
            try:
                env = make_env(game_log_path=os.path.join(d, "p1_games.jsonl")); res = run(gather([play(env, s, upd) for s in range(8)]))
                return [(r.total_reward, r.episode_length, [(m.role, m.content) for m in r.trajectory.messages], r.trajectory.info.get("outcome")) for r in res]
            finally: core.OPP_LOG_ON = True
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ra, rb = one(True, a), one(False, b)
            assert ra == rb, "trajectories/rewards differ with the opponent log on"
            ga = sorted(open(os.path.join(a, "p1_games.jsonl")).read().splitlines()); gb = sorted(open(os.path.join(b, "p1_games.jsonl")).read().splitlines())
            assert ga == gb and len(ga) == 8, "p1_games.jsonl differs"
            od = os.path.join(a, "ckpt", "opp_replies"); assert os.path.isdir(od) and not os.path.exists(os.path.join(b, "ckpt")), "opp_replies on/off"
            L = [json.loads(l) for f in os.listdir(od) for l in open(os.path.join(od, f))]
            assert len(L) == 8 and {(x["update_index"], x["slot"]) for x in L} == {(5, s) for s in range(8)}
            games = {(json.loads(l)["update_index"], json.loads(l)["slot"]): json.loads(l) for l in ga}
            for x in L:
                g = games[(x["update_index"], x["slot"])]
                assert len(x["turns"]) == g["stats"]["opp_calls"] and x["opp_seat"] == 1 - x["seat"] and all({"round", "reply", "finish", "valid"} <= set(t_) for t_ in x["turns"])
                assert [t_["round"] for t_ in x["turns"]] == list(range(1, len(x["turns"]) + 1)) and all(t_["reply"] for t_ in x["turns"])
            n1 = sum(len(open(os.path.join(od, f)).readlines()) for f in os.listdir(od))
            one(True, a)                                       # a re-run of the same update (resume): appended again, dedupe by key gives the same content
            L2 = [json.loads(l) for f in sorted(os.listdir(od)) for l in open(os.path.join(od, f))]
            assert len(L2) == 2 * n1; by = {}
            for x in L2: by[(x["update_index"], x["slot"])] = x
            assert len(by) == 8 and {k: v["turns"] for k, v in by.items()} == {(x["update_index"], x["slot"]): x["turns"] for x in L}
            print("   opponent replies logged for 8 episodes, outcomes identical with/without, resume appends dedupe by (update, slot); ~%d bytes/episode" % (os.path.getsize(os.path.join(od, os.listdir(od)[0])) // max(1, n1)))

    @t
    def hp_env_logs_opponent_replies_and_reward_parts():
        """ crater_p1_hp env: opp_replies written, p1_games stats carry the outcome term, the health term, hp lost and the ending kind."""
        from crater_p1_hp.halo_env import CraterP1HpEnvironment
        async def default_opp(prompt_text): return valid_reply(core.wrapped(prompt_text), "p")
        with tempfile.TemporaryDirectory() as d:
            env = CraterP1HpEnvironment(run_seed=RUN_SEED, max_turns=25, opponent_fn=default_opp, game_log_path=os.path.join(d, "p1_games.jsonl"))
            RR = run(gather([play(env, s, 3) for s in range(8)]))
            RR2 = [r_ for r_ in RR if "outcome/reward_outcome" in r_.metrics]; assert RR2, "no finished game carried the reward-part metrics"
            for r_ in RR2:                                                 # the four reward parts are rollout metrics (overview charts) and add up to the reward
                mm = r_.metrics; assert abs(mm["outcome/reward_outcome"] + mm["outcome/reward_health"] + mm["outcome/reward_offmap"] + mm["outcome/reward_nodamage"] - r_.total_reward) < 1e-6 and 0 <= mm["outcome/offmap_shot_share"] <= 1, (mm, r_.total_reward)
            G = [json.loads(l) for l in open(os.path.join(d, "p1_games.jsonl"))]
            assert len(G) == 8 and all({"hp_terminal", "hp_shaping", "hp_own_lost", "hp_enemy_lost", "reward_end_kind", "old_reward"} <= set(g["stats"]) for g in G)
            od = os.path.join(d, "ckpt", "opp_replies"); L = [json.loads(l) for f in os.listdir(od) for l in open(os.path.join(od, f))]
            assert len(L) == 8 and all(x["turns"] and all(t_["reply"] and "finish" in t_ and "chars" in t_ for t_ in x["turns"]) for x in L)
            assert {x["seat"] for x in L} == {0, 1}, "both seats of the map must be logged"

    @t
    def concurrent_16_games_no_deadlock_overlap_and_threads():
        async def slow_opp(p):
            await asyncio.sleep(random.Random(p[:50]).random() * 0.01); return valid_reply(core.wrapped(p), "p")
        for overlap in (True, False):
            env = make_env(slow_opp, overlap_opponent=overlap); t0 = time.time()
            res = run(gather([play(env, s, 7) for s in range(32)]))
            assert len(res) == 32 and all(r.trajectory.done for r in res) and not env._trajectories.keys() - set(), "leak" if env._trajectories else ""
            print(f"   16 games (32 seat-episodes) overlap={overlap}: {time.time() - t0:.1f}s")
        eps = core.run_games(random_policy, 16, 8, RUN_SEED, concurrency=16)
        assert len(eps) == 32
        import threading; assert threading.active_count() <= 3
        pend = [t_ for t_ in asyncio.all_tasks()] if False else []

    @t
    def reward_transport_is_identity_and_advantage_is_payoff_minus_batch_mean():
        import ast, math
        HAL = os.path.join(ROOT, "..", "halo-private", "halo")
        # (1) the six payoffs through the REAL env + Halo's own reward composition: total_reward == payoff exactly, components {turn_shaping 0, spiral payoff, objective 0}
        async def bad_opp(p): return "no box", "stop"
        got = {}
        for slot in range(0, 60, 2):
            r = run(play(make_env(), slot, 21)); got.setdefault({1.0: "win", -1.0: "loss", 0.0: "draw"}.get(r.total_reward, "other"), r)
        got["draw"] = run(play(make_env(), 0, 0, own_fn=passive_policy)) if "draw" not in got else got["draw"]
        got["own_invalid"] = run(play(make_env(), 4, 0, own_fn=invalid_policy)); got["opp_invalid"] = run(play(make_env(bad_opp), 4, 0))
        assert {"win", "loss", "draw", "own_invalid", "opp_invalid"} <= set(got), set(got)
        want = {"win": 1.0, "loss": -1.0, "draw": 0.0, "own_invalid": -1.5, "opp_invalid": 0.5}
        for k, r in got.items():
            if k in want:
                comp = r.trajectory.info["reward_components"]
                assert r.total_reward == want[k] and r.trajectory.total_reward == want[k], (k, r.total_reward)
                assert comp["reward/spiral"] == want[k] and comp["reward/objective"] == 0.0 and comp["reward/turn_shaping"] == 0.0 and sum(comp.values()) == want[k], (k, comp)
        # both invalid (engine payoff of the double_invalid end, extracted exactly as the env does): -1.5 for either seat
        for seat in (0, 1):
            ep = core.SeatEpisode(RUN_SEED, 0, seat); ep.game.step([{"action": None, "invalid": "x"}, {"action": None, "invalid": "y"}])
            assert ep._finish(True, True) == -1.5 and ep.stats["invalid_side"] == "both"
        payoffs = [1.0, -1.0, 0.0, -1.5, 0.5, -1.5]
        # (2) Halo's advantage code path, scale_rewards "none": read from the source (torch is not installed here, so the arithmetic is mirrored in float64 and the source lines are pinned)
        src = open(os.path.join(HAL, "trainers", "grpo", "objective", "advantages.py")).read()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "group_relative_advantages")
        body = ast.get_source_segment(src, fn)
        assert "advantages = rewards - mean" in body and "elif scales_rewards(scale_rewards):" in body                 # mean-only baseline, scaling only under scales_rewards
        sr = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "scales_rewards"); ns = {}
        exec(ast.get_source_segment(src, sr), ns); assert ns["scales_rewards"]("none") is False and ns["scales_rewards"](None) is False   # "none" -> no std division
        cfg = open(os.path.join(ROOT, "results", "configs", "T4_selfplay.yaml")).read(); assert "scale_rewards: none" in cfg and "moves_per_update: 128" in cfg
        def advantages(rewards, valid):                      # mirror of group_relative_advantages(scale_rewards="none", valid_mask) with ONE group = the whole batch
            vm = [r for r, v in zip(rewards, valid) if v]; mean = sum(vm) / len(vm) if vm else sum(rewards) / len(rewards)
            return [r - mean for r in rewards]
        rng = random.Random(5)
        for _ in range(200):
            batch = [rng.choice(payoffs) for _ in range(rng.randint(4, 40))]; valid = [rng.random() > 0.1 for _ in batch]
            if not any(valid): continue
            adv = advantages(batch, valid); mean = sum(b for b, v in zip(batch, valid) if v) / sum(valid)
            for r, a in zip(batch, adv): assert abs(a - (r - mean)) < 1e-9
            # relative sizes untouched: advantage differences equal payoff differences (invalid -1.5 vs win +1 stays 2.5)
            for i in range(len(batch) - 1): assert abs((adv[i] - adv[i + 1]) - (batch[i] - batch[i + 1])) < 1e-9
        # (3) end-to-end on real env episodes: advantage of each episode = its total_reward minus the mean over the valid episodes
        eps = [got[k] for k in ("win", "loss", "draw", "own_invalid", "opp_invalid")]
        rew = [r.total_reward for r in eps]; adv = advantages(rew, [True] * 5); m = sum(rew) / 5
        assert all(abs(a - (p - m)) < 1e-9 for a, p in zip(adv, [1.0, -1.0, 0.0, -1.5, 0.5]))
        print("   transport: payoffs through Halo's reward composition ==", {k: r.total_reward for k, r in got.items() if k in want}, "; batch-mean advantage identity checked on 200 random batches (float32 trainer rounds at about 1e-7)")

    @t
    def opponent_http_payload_is_the_rollout_request_shape():
        o = HE.HttpOpponent(["http://127.0.0.1:8000/"], "crater", 1.0, 1.0, 4096)
        body = o.payload("PROMPT")
        assert body == {"messages": [{"role": "user", "content": "PROMPT"}], "temperature": 1.0, "top_p": 1.0, "max_tokens": 4096, "model": "crater"}
        assert o.urls == ["http://127.0.0.1:8000"]
        try: HE.HttpOpponent([], "m")
        except ValueError: pass
        else: raise AssertionError("empty opponent_urls accepted")

    @t
    def no_leaked_opponent_tasks_after_invalid_end():
        async def go():
            env = make_env(overlap_opponent=True)
            r = await play(env, 0, 0, own_fn=invalid_policy)
            await asyncio.sleep(0.05)
            return [t_ for t_ in asyncio.all_tasks() if t_ is not asyncio.current_task() and not t_.done()]
        assert run(go()) == []

    return T


if __name__ == "__main__":
    ok = bad = 0
    for f in tests():
        t0 = time.time()
        try: f(); ok += 1; print(f"PASS {f.__name__} ({time.time() - t0:.1f}s)")
        except Exception as e:
            bad += 1; import traceback; print(f"FAIL {f.__name__}: {e!r}"); traceback.print_exc()
    print(f"{ok} passed, {bad} failed"); sys.exit(1 if bad else 0)
