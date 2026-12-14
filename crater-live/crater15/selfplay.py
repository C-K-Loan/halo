#!/usr/bin/env python3
"""Crater 1.5 self-play driver for the prompt test.
  python3 -m crater15.selfplay --dry-run [--prompt P2]       prints the exact requests (round 1 for both seats, and round 3 with history), never a key; writes runs/dryrun.json
  python3 -m crater15.selfplay estimate                       worst-case and expected cost table, no request text
  python3 -m crater15.selfplay run --go --prompt P1..P5       REFUSES without --go. One prompt per invocation; each needs the owner's own go.
Setup (the author, 2026-12-11): Mistral Small 4 (mistral-small-2603, reasoning_effort 'none', temperature 0.3, max_tokens 1024), BOTH seats the same model, 5 rounds (parallel play),
seed 3005, a FRESH prompt per round and seat (rules + state + last 2 rounds; no chat history, no system prompt), template per run = templates/<P>.txt or --template FILE.
An invalid answer ends the match at once (invalid-answer rewards in the match result). Raw request+response are appended to runs/<P>/calls.jsonl BEFORE parsing.
One retry max per call (network / 429 / 5xx only). HARD_USD per run: a call whose worst case would pass it is not sent. Key: `your secret manager (key: shared/mistral_key)`, read at run
time, never printed or logged. Requests contain only the game text (no names, no project details)."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, urllib.error, urllib.request, uuid
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import par_sim as P, parse, prompt as Pr, policies as Q

HERE = os.path.dirname(os.path.abspath(__file__))
URL, HOST = "https://api.mistral.ai/v1/chat/completions", "api.mistral.ai"
MODEL, PM_IN, PM_OUT = "mistral-small-2603", 0.15, 0.60          # USD per million tokens
TEMP, MAX_TOKENS, SEED, ROUNDS = 0.3, 1024, 3005, 5
CHARS_PER_TOK_WORST = 2.3         # worst-case input estimate (measured 2.43 to 2.83 chars per token on Small 4 with Crater text)
HARD_USD_DEFAULT = 0.05           # per prompt run (10 calls); the worst case of 10 calls is about 0.015 (see estimate)
ALLOWED_KEYS = {"model", "messages", "max_tokens", "temperature", "reasoning_effort"}


PROMPTS_RUN1 = [f"P{n}" for n in range(1, 6)]
RUN2 = {"prompts": ["P1"], "rounds": 3, "max_tokens": 4096, "dir": "runs2", "tg_hard_usd": 0.05}   # --run-set run2: ONE arm P1 (FINAL template: full rules + compact ORDERED answer, no examples; x 3 rounds x 2 seats = 6 calls, cap 4096, output runs2/P1[-tg]/ (runs/ stays untouched; the arms P1c and PFa stay on disk, not in the set)


def run_dir(prompt, tg=False, run_set=None): return os.path.join(HERE, RUN2["dir"] if run_set == "run2" else "runs", prompt + ("-tg" if tg else ""))


def template_path(name, override=None): return override or os.path.join(HERE, "templates", name + ".txt")


TG_MAX_TOKENS, TG_MAX_RESTARTS, TG_ATTEMPTS, TG_HARD_USD_DEFAULT = 2048, 2, 3, 0.20   # teacher-gen mode (opt-in): cap 2048, 3 attempts per turn, 2 restarts, USD cap over ALL attempts+restarts
TG_FAIL_RATE = 0.35               # observed share of invalid calls in the earlier P1-P5 run (cut off at 1024 mostly); used only by the expected-cost estimate


class HardCap(SystemExit):
    """Raised before a call whose worst case would pass the hard USD cap (is a SystemExit, so default mode exits exactly as before)."""


def body(text, max_tokens=MAX_TOKENS, temperature=None):    # temperature None = the old default TEMP (0.3); top_p is never sent (API default)
    b = {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": TEMP if temperature is None else temperature, "reasoning_effort": "none"}
    assert set(b) <= ALLOWED_KEYS
    return b


def worst_usd(b): return (sum(len(m["content"]) for m in b["messages"]) / CHARS_PER_TOK_WORST * PM_IN + b["max_tokens"] * PM_OUT) / 1e6


def sample_game(rounds_played, seed=SEED):
    """A game state with `rounds_played` oracle rounds behind it (for dry run and estimates only)."""
    g = P.Game(seed)
    for _ in range(rounds_played):
        if g.end: break
        acts = []
        for t in (0, 1):
            a, _ = Q.choose("naive", g.s, t); acts.append(parse.parse_reply(P.view(g.s, t), "\\boxed{" + json.dumps(a) + "}"))
        g.step(acts)
    return g


def estimate(print_=True, prompts=None, rounds=ROUNDS, max_tokens=MAX_TOKENS):
    """Worst case for `prompts` (default P1..P5) x `rounds` x 2 seats calls (default 5 rounds = 50 calls); prompts from the real builder (round 1: no history; rounds 3+: 2 rounds of history)."""
    rows, tot_worst, tot_exp = [], 0.0, 0.0; prompts = prompts or PROMPTS_RUN1; nc = 2 * rounds
    g1, g3 = sample_game(0), sample_game(2)
    for name in prompts:
        tp = template_path(name); sizes = []
        for g in (g1, g3): sizes.append(len(Pr.build_prompt(g, 0, tp)[0]))
        per_round = ([sizes[0]] + [sizes[1]] * (rounds - 1))[:rounds]           # round 2 has one round of history: counted as round 3+, a slight over-estimate
        worst = sum(2 * ((c / CHARS_PER_TOK_WORST) * PM_IN + max_tokens * PM_OUT) / 1e6 for c in per_round)
        exp_in = sum(2 * c / 2.6 for c in per_round); exp_out = nc * 660                      # chars/2.6 tokens; 660 out per reply (Small 4 measured 376 to 952)
        exp = (exp_in * PM_IN + exp_out * PM_OUT) / 1e6
        rows.append({"prompt": name, "chars_round1": sizes[0], "chars_round3": sizes[1], "worst_usd_10_calls": worst, "expected_usd_10_calls": exp}); tot_worst += worst; tot_exp += exp
    if print_:
        print(f"{'prompt':7s} {'chars r1':>9s} {'chars r3+':>9s} {f'worst USD/{nc} calls':>19s} {f'expected USD/{nc} calls':>22s}")
        for r in rows: print(f"{r['prompt']:7s} {r['chars_round1']:9d} {r['chars_round3']:9d} {r['worst_usd_10_calls']:19.5f} {r['expected_usd_10_calls']:22.5f}")
        print(f"TOTAL {nc * len(prompts)} calls: worst case {tot_worst:.4f} USD (every reply hits max_tokens {max_tokens}, input at chars/{CHARS_PER_TOK_WORST}); expected {tot_exp:.4f} USD (660 out tokens, chars/2.6)")
        print("reference: earlier real calls 0.00085 USD with the full rules (1864 in / 952 out), 0.0004 without (1078 in / 376 out)")
    return {"rows": rows, "worst_total": tot_worst, "expected_total": tot_exp}


def estimate_tg(max_tokens=TG_MAX_TOKENS, max_restarts=TG_MAX_RESTARTS, p=TG_FAIL_RATE, hard=TG_HARD_USD_DEFAULT, print_=True, prompts=None, rounds=ROUNDS):
    """Teacher-gen mode, per prompt: 5 rounds x 2 seats. WORST = every turn uses all 3 attempts, all hitting max_tokens, and every run attempt (1 + max_restarts) is used
    (an aborted attempt is cut at its last turn, so 30 calls per run attempt). EXPECTED = per-call invalid rate p (independent), turn aborts with p^3, a failed call costs input + max_tokens out,
    a valid one 660 out; a run attempt processes seat-turns in order until one aborts; restarts as needed up to the limit (approximation: the aborting turn is costed at its average)."""
    g1, g3 = sample_game(0), sample_game(2); rows = []; tw = te = 0.0; q = p ** TG_ATTEMPTS; R = 1 + max_restarts; prompts = prompts or PROMPTS_RUN1
    for name in prompts:
        tp = template_path(name); sz = [len(Pr.build_prompt(g, 0, tp)[0]) for g in (g1, g3)]; per_round = ([sz[0]] + [sz[1]] * (rounds - 1))[:rounds]
        worst_call = [((c / CHARS_PER_TOK_WORST) * PM_IN + max_tokens * PM_OUT) / 1e6 for c in per_round]
        worst = R * sum(2 * TG_ATTEMPTS * w for w in worst_call)
        turn_cost = []                                                      # expected cost of one seat-turn per round index (10 seat-turns in order)
        for c in per_round:
            cin = (c / 2.6) * PM_IN / 1e6; cs = cin + 660 * PM_OUT / 1e6; cf = cin + max_tokens * PM_OUT / 1e6
            t = sum(p ** k for k in range(TG_ATTEMPTS)) * ((1 - p) * cs + p * cf); turn_cost += [t, t]
        e_att = sum((1 - q) ** j * t for j, t in enumerate(turn_cost)); p_abort = 1 - (1 - q) ** len(turn_cost)
        exp = sum(p_abort ** k * e_att for k in range(R)); e_restarts = sum(p_abort ** k for k in range(1, R)); p_giveup = p_abort ** R
        rows.append({"prompt": name, "worst_usd": worst, "expected_usd": exp, "expected_restarts": e_restarts, "p_turn_abort": q, "p_run_attempt_abort": p_abort, "p_give_up": p_giveup})
        tw += worst; te += exp
    out = {"rows": rows, "worst_total": tw, "expected_total": te, "hard_usd_default": hard, "max_tokens": max_tokens, "fail_rate": p}
    if print_:
        print(f"TEACHER-GEN estimate: {len(prompts)} prompts x {rounds} rounds x 2 seats, max_tokens {max_tokens}, <= {TG_ATTEMPTS} attempts per turn, <= {max_restarts} restarts, temperature {TEMP} (retries are fresh samples)")
        print(f"{'prompt':7s} {'worst USD':>10s} {'expected USD':>13s} {'E restarts':>11s} {'P(turn aborts)':>15s} {'P(run attempt aborts)':>22s} {'P(give up)':>11s}")
        for r in rows: print(f"{r['prompt']:7s} {r['worst_usd']:10.4f} {r['expected_usd']:13.4f} {r['expected_restarts']:11.2f} {r['p_turn_abort']:15.4f} {r['p_run_attempt_abort']:22.3f} {r['p_give_up']:11.3f}")
        print(f"TOTAL: worst {tw:.4f} USD (all turns 3 attempts at the cap, all {R} run attempts used = {R * 6 * rounds} calls per prompt); expected {te:.4f} USD at invalid rate {p:.0%} per call (observed ~35% at max_tokens 1024; at 2048 it should be lower, so this is conservative)")
        print(f"default --hard-usd in this mode: {hard} per prompt run, covering all attempts and restarts")
        mw, me = max(r["worst_usd"] for r in rows), max(r["expected_usd"] for r in rows)
        print(f"hard-cap suggestion per prompt: largest worst case {mw:.4f} (all {R} run attempts at full cost), largest expected {me:.4f}; one full run attempt at worst case = {mw / R:.4f} -> --hard-usd {round(1.2 * mw / R, 2)} (covers any single run attempt at worst case plus a restart start; about 4x expected; the Caller refuses a call that would pass it)")
    return out


def dry_run(only=None, tg=False, max_tokens=MAX_TOKENS, run_set=None, rounds=ROUNDS, hard=None):
    OUTD = os.path.relpath(run_dir("<P>", tg, run_set), HERE)
    L = [f"DRY RUN: nothing sent. POST {URL}; header Authorization: Bearer <key from `your secret manager (key: shared/mistral_key)`, read at run time only, never printed>; Content-Type: application/json",
         f"model {MODEL}, reasoning_effort none, temperature {TEMP}, max_tokens {max_tokens}, seed {SEED}, {rounds} rounds, both seats the same model, one retry max, HARD_USD {hard if hard is not None else (TG_HARD_USD_DEFAULT if tg else HARD_USD_DEFAULT)} per prompt run"
         + (f"\nTEACHER-GEN: an invalid turn is replayed (same prompt, same pre-round state, fresh sample) up to {TG_ATTEMPTS - 1} times; 3 failures abort the match and restart it (max {TG_MAX_RESTARTS} restarts); output {OUTD}/\n" if tg else f"\noutput {OUTD}/calls.jsonl\n")]
    out = {}
    names = RUN2["prompts"] if run_set == "run2" else PROMPTS_RUN1
    for name in names:
        if only and name != only: continue
        tp = template_path(name)
        for label, g in (("round 1", sample_game(0)), ("round 3 (history of 2 oracle rounds)", sample_game(2))):
            for seat in (0, 1):
                text, meta = Pr.build_prompt(g, seat, tp); b = body(text, max_tokens)
                out[f"{name}/{label}/seat{seat}"] = {"grammar": meta.get("grammar", "json"), "body": b, "worst_usd": worst_usd(b)}
                if label == "round 1" or seat == 0:
                    L.append(f"===== {name} {label} seat {'AB'[seat]} (grammar {meta.get('grammar', 'json')}; {len(text)} chars; worst case {worst_usd(b):.5f} USD) =====")
                    L.append(json.dumps({k: v for k, v in b.items() if k != "messages"}) + "\nmessages = [{role: user, content:}] (no system message); content =\n" + text + "\n")
    print("\n".join(L)); kw = dict(prompts=names, rounds=rounds)
    est = estimate_tg(max_tokens, hard=hard if hard is not None else TG_HARD_USD_DEFAULT, **kw) if tg else estimate(True, max_tokens=max_tokens, **kw)
    dd = os.path.join(HERE, RUN2["dir"]) if run_set == "run2" else os.path.join(HERE, "runs"); os.makedirs(dd, exist_ok=True)
    json.dump({"status": "not_run", "requests": out, "estimate": est}, open(os.path.join(dd, "dryrun_tg.json" if tg else "dryrun.json"), "w"), indent=1)


# ------------------------------------------------------------------ calling
def key():   # inside a Modal container the key comes from the Modal secret (env MISTRAL_API_KEY); on the host from secret manager
    if os.environ.get("MISTRAL_API_KEY"): return os.environ["MISTRAL_API_KEY"].strip()
    return subprocess.run(["secret-tool", "get", "shared/mistral_key"], capture_output=True, text=True, check=True).stdout.strip()


class Caller:
    def __init__(self, run_id, prompt, calls_path, keyval, hard, tg=False, max_tokens=MAX_TOKENS, temperature=None):
        self.temperature = TEMP if temperature is None else temperature
        self.run_id, self.prompt, self.path, self.k, self.hard, self.spent, self.n = run_id, prompt, calls_path, keyval, hard, 0.0, 0
        self.tg, self.max_tokens = tg, max_tokens        # tg: log the network retry as net_attempt (the field `attempt` is the replay attempt 1..3 there)

    def transport(self, r):
        with urllib.request.urlopen(r, timeout=300) as resp: return json.load(resp)

    def log(self, rec):
        with open(self.path, "a") as f: f.write(json.dumps(rec) + "\n")

    def call(self, text, meta):
        b = body(text, self.max_tokens, self.temperature); na = "net_attempt" if self.tg else "attempt"
        if self.spent + worst_usd(b) > self.hard:
            raise HardCap(f"HARD_USD {self.hard} would be exceeded (spent {self.spent:.5f}, this call worst case {worst_usd(b):.5f}); stop")
        data = json.dumps(b).encode(); err = None; self.n += 1
        if self.tg: meta = {**meta, "temperature": b["temperature"], "top_p": None}     # tg runs only; old logs unchanged
        for attempt in range(2):                                              # one retry max
            r = urllib.request.Request(URL, data, {"Content-Type": "application/json", "Accept": "application/json", "Authorization": "Bearer " + self.k})
            assert r.host == HOST and r.full_url.startswith("https://api.mistral.ai/")
            t0 = time.time()
            try:
                js = self.transport(r)
            except urllib.error.HTTPError as e:
                err = {"http_error": e.code, "body": e.read()[:500].decode("utf-8", "replace")}
                self.log({"kind": "raw", "run": self.run_id, "prompt": self.prompt, "call": self.n, na: attempt, "ts": time.time(), "request": b, "error": err, **meta})
                if e.code in (429, 500, 502, 503, 504) and attempt == 0: time.sleep(5); continue
                break
            except (TimeoutError, ConnectionError, urllib.error.URLError) as e:
                err = {"net_error": repr(e)[:200]}
                self.log({"kind": "raw", "run": self.run_id, "prompt": self.prompt, "call": self.n, na: attempt, "ts": time.time(), "request": b, "error": err, **meta})
                if attempt == 0: time.sleep(5); continue
                break
            secs = round(time.time() - t0, 3)
            self.log({"kind": "raw", "run": self.run_id, "prompt": self.prompt, "call": self.n, na: attempt, "ts": time.time(), "seconds": secs, "request": b, "response": js, **meta})   # BEFORE parsing
            ch = js["choices"][0]; u = js.get("usage") or {}; cc = ch["message"].get("content") or ""
            if isinstance(cc, list): cc = "".join(x.get("text", "") for x in cc if x.get("type") == "text")
            tin, tout = u.get("prompt_tokens", 0), u.get("completion_tokens", 0); cost = (tin * PM_IN + tout * PM_OUT) / 1e6; self.spent += cost
            return {"reply": cc, "finish": ch.get("finish_reason"), "tokens_in": tin, "tokens_out": tout, "seconds": secs, "cost_usd": round(cost, 6), "attempt": attempt}
        return {"failed": True, "error": err}


def run(a):
    if not a.go: raise SystemExit("refusing: run needs --go (only after the owner's own go; one prompt per go)")
    if not a.prompt: raise SystemExit("--prompt P1..P5 required (run 2: --run-set run2 --prompt P1)")
    if a.teacher_gen: return main_tg(a)
    tp = template_path(a.prompt, a.template); _, meta = Pr.load_template(tp); grammar = a.grammar or meta.get("grammar", "json")
    d = run_dir(a.prompt, False, a.run_set); os.makedirs(d, exist_ok=True); path = os.path.join(d, "calls.jsonl")
    if os.path.exists(path) and os.path.getsize(path): raise SystemExit(f"{path} already has records: move it away on purpose first")
    cl = Caller(uuid.uuid4().hex[:8], a.prompt, path, key(), a.hard_usd, max_tokens=a.max_tokens)
    g = P.Game(a.seed, cap=P.CAP_ROUNDS)
    cl.log({"kind": "run_start", "run": cl.run_id, "prompt": a.prompt, "template": tp, "grammar": grammar, "seed": a.seed, "rounds": a.rounds, "model": MODEL, "collide_r": P.COLLIDE_R, "max_tokens": a.max_tokens, "run_set": a.run_set})
    for r in range(a.rounds):
        parsed = []
        for seat in (0, 1):
            text, _ = Pr.build_prompt(g, seat, tp)
            rec = cl.call(text, {"round": r + 1, "seat": "AB"[seat]})
            if rec.get("failed"): p = {"action": None, "invalid": "call failed: " + json.dumps(rec["error"])[:200], "note": "", "box": None}
            else: p = parse.parse_reply(P.view(g.s, seat), rec["reply"], rec["finish"], grammar)
            cl.log({"kind": "parsed", "run": cl.run_id, "prompt": a.prompt, "round": r + 1, "seat": "AB"[seat], "valid": p["invalid"] is None, "invalid_reason": p["invalid"], "action": p["action"],
                    "note": p["note"], "box": p["box"], **{k: rec.get(k) for k in ("tokens_in", "tokens_out", "seconds", "cost_usd", "finish", "attempt")}})
            parsed.append(p)
        rec = g.step(parsed)
        if rec: cl.log({"kind": "round", "run": cl.run_id, "round": r + 1, "damage": rec["damage"], "hp": rec["end"]["hp"], "x": rec["end"]["x"], "collision": rec.get("collision"), "text": Pr.describe_round(rec, 0, g.cap)})
        if g.end: break
    cl.log({"kind": "match_end", "run": cl.run_id, "end": g.end, "rounds_played": len(g.rounds), "hp": [w.hp for w in g.s.worms], "spent_usd": round(cl.spent, 6)})
    print(f"{a.prompt}: {len(g.rounds)} rounds, end {g.end}, spent {cl.spent:.5f} USD; log {path}")


def run_tg(a, cl, tp, grammar, d):
    """Teacher-gen loop. `cl` is a Caller(tg=True) (injected so tests can use a fake transport). Returns a summary dict."""
    base = cl.run_id; summary = {"status": "gave_up", "run_attempts": 0, "restarts": 0}
    for k in range(1, 2 + a.max_restarts):
        cl.run_id = f"{base}-{k}"; summary["run_attempts"] = k; summary["restarts"] = k - 1; spent0 = cl.spent
        g = P.Game(a.seed, cap=P.CAP_ROUNDS); common = {"run": cl.run_id, "match": base, "run_attempt": k, "prompt": a.prompt}
        cl.log({"kind": "run_start", **common, "restart_of": None if k == 1 else f"{base}-{k - 1}", "template": tp, "grammar": grammar, "seed": a.seed, "rounds": a.rounds, "model": MODEL,
                "collide_r": P.COLLIDE_R, "teacher_gen": True, "max_tokens": cl.max_tokens, "temperature": getattr(cl, "temperature", TEMP), "top_p": None, "top_p_note": "not sent (API default)", "attempts_per_turn": TG_ATTEMPTS, "max_restarts": a.max_restarts,
                "hard_usd": cl.hard, "run_set": getattr(a, "run_set", None), "note": "retries are fresh samples at the same temperature, same prompt, same pre-round state"})
        abort = None
        try:
            for r in range(a.rounds):
                prompts = {s: Pr.build_prompt(g, s, tp)[0] for s in (0, 1)}      # built ONCE from the pre-round state: every attempt of a seat re-sends exactly this text
                acc, first = {}, {}
                for att in range(1, TG_ATTEMPTS + 1):
                    for seat in (0, 1):
                        if seat in acc: continue
                        meta = {"round": r + 1, "seat": "AB"[seat], "run_attempt": k, "match": base, "attempt": att, "retry_of": first.get(seat), "attempt_kind": "first" if att == 1 else "retry"}
                        n0 = cl.n + 1; rec = cl.call(prompts[seat], meta)
                        if att == 1: first[seat] = n0
                        if rec.get("failed"): p = {"action": None, "invalid": "call failed: " + json.dumps(rec["error"])[:200], "note": "", "box": None}
                        else: p = parse.parse_reply(P.view(g.s, seat), rec["reply"], rec["finish"], grammar)
                        ok = p["invalid"] is None
                        cl.log({"kind": "parsed", **common, "round": r + 1, "seat": "AB"[seat], "attempt": att, "retry_of": first.get(seat) if att > 1 else None, "call": n0, "attempt_kind": meta["attempt_kind"],
                                "valid": ok, "accepted": ok, "invalid_reason": p["invalid"], "action": p["action"], "note": p["note"], "box": p["box"],
                                **{kk: rec.get(kk) for kk in ("tokens_in", "tokens_out", "seconds", "cost_usd", "finish")}})
                        if ok: acc[seat] = p
                missing = [s for s in (0, 1) if s not in acc]
                if missing: abort = f"round {r + 1} seat {'AB'[missing[0]]}: {TG_ATTEMPTS} attempts all invalid"; break
                rec = g.step([acc[0], acc[1]])
                if rec: cl.log({"kind": "round", **common, "round": r + 1, "damage": rec["damage"], "hp": rec["end"]["hp"], "x": rec["end"]["x"], "collision": rec.get("collision"), "text": Pr.describe_round(rec, 0, g.cap)})
                if g.end: break
        except HardCap as e:
            cl.log({"kind": "match_end", **common, "status": "hard_cap", "reason": str(e), "rounds_played": len(g.rounds), "spent_usd": round(cl.spent - spent0, 6), "total_spent_usd": round(cl.spent, 6)})
            summary["status"] = "hard_cap"; break
        if abort:
            cl.log({"kind": "match_end", **common, "status": "aborted", "reason": abort, "rounds_played": len(g.rounds), "spent_usd": round(cl.spent - spent0, 6), "total_spent_usd": round(cl.spent, 6)})
            continue
        cl.log({"kind": "match_end", **common, "status": "completed", "end": g.end, "rounds_played": len(g.rounds), "hp": [w.hp for w in g.s.worms], "spent_usd": round(cl.spent - spent0, 6), "total_spent_usd": round(cl.spent, 6)})
        summary["status"] = "completed"; break
    summary["spent_usd"] = round(cl.spent, 6); cl.log({"kind": "tg_summary", "match": base, "prompt": a.prompt, **summary}); return summary


def main_tg(a):
    tp = template_path(a.prompt, a.template); _, meta = Pr.load_template(tp); grammar = a.grammar or meta.get("grammar", "json")
    d = run_dir(a.prompt, True, a.run_set); os.makedirs(d, exist_ok=True); path = os.path.join(d, "calls.jsonl")
    if os.path.exists(path) and os.path.getsize(path): raise SystemExit(f"{path} already has records: move it away on purpose first")
    cl = Caller(uuid.uuid4().hex[:8], a.prompt, path, key(), a.hard_usd, tg=True, max_tokens=a.max_tokens)
    s = run_tg(a, cl, tp, grammar, d)
    print(f"{a.prompt} teacher-gen: {s['status']}, run attempts {s['run_attempts']}, restarts {s['restarts']}, spent {s['spent_usd']:.5f} USD of cap {a.hard_usd}; log {path}")
    if s["status"] != "completed": raise SystemExit(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", nargs="?", choices=("run", "estimate"))
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--go", action="store_true"); ap.add_argument("--prompt"); ap.add_argument("--template"); ap.add_argument("--grammar", choices=("json", "compact"))
    ap.add_argument("--seed", type=int, default=SEED); ap.add_argument("--rounds", type=int, default=None); ap.add_argument("--hard-usd", type=float, default=None)
    ap.add_argument("--teacher-gen", action="store_true", help="opt-in: replay an invalid turn up to 2 times, restart the match when a seat fails 3 times (see TEACHER_GEN_NOTES.md)")
    ap.add_argument("--max-tokens", type=int, default=None); ap.add_argument("--max-restarts", type=int, default=TG_MAX_RESTARTS)
    ap.add_argument("--run-set", choices=("run2",), default=None, help="run2: ONE arm P1 (final, compact ordered answer) x 3 rounds (6 calls), cap 4096, output crater15/runs2/<prompt>[-tg]/ (defaults only; flags still override)")
    a = ap.parse_args(); r2 = a.run_set == "run2"
    if a.rounds is None: a.rounds = RUN2["rounds"] if r2 else ROUNDS
    if a.hard_usd is None: a.hard_usd = (RUN2["tg_hard_usd"] if r2 else TG_HARD_USD_DEFAULT) if a.teacher_gen else HARD_USD_DEFAULT
    if a.max_tokens is None: a.max_tokens = RUN2["max_tokens"] if r2 else (TG_MAX_TOKENS if a.teacher_gen else MAX_TOKENS)
    os.makedirs(os.path.join(HERE, RUN2["dir"] if r2 else "runs"), exist_ok=True)
    names = RUN2["prompts"] if r2 else None
    if a.dry_run: dry_run(a.prompt, a.teacher_gen, a.max_tokens, a.run_set, a.rounds, a.hard_usd)
    elif a.cmd == "estimate": estimate_tg(a.max_tokens, a.max_restarts, hard=a.hard_usd, prompts=names, rounds=a.rounds) if a.teacher_gen else estimate(prompts=names, rounds=a.rounds, max_tokens=a.max_tokens)
    elif a.cmd == "run": run(a)
    else: ap.print_help()
