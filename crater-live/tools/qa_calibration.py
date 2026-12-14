#!/usr/bin/env python3
"""QA calibration pre-phase made MEASUREMENT ONLY by. CPU side: stdlib + crater_q (no GPU here; the server is any vLLM OpenAI-compatible endpoint).
For each GROUP (5 families x 3 bands = 15, plus `rebound` = wall-rebound questions) K FIXED held-out questions (chosen once by seed, listed in calibration_questions.json, the same for every model)
are answered N times by the model at the TRAINING sampling settings (T 1.0, top-p 1.0, cap 4096, ONE user message = system text + question, like the T6 base wrapper; the server applies the base chat template)
and graded by the SAME grade path as the T6 environment (crater_q.halo_env.grade_reply: a cut reply is 0 and never graded). Every reply is saved with its grade.
Output (--out DIR): replies.jsonl, calibration_report.json, calibration_report.md. Per group: right of K*N, questions with >=1 right of K, cut share, unparsable share (parsed False, not cut), mean tokens, plus an INFORMATIONAL status
(`no_signal` = 0 right, `all_right`, `signal`). NOTHING is skipped or re-weighted by this tool and nothing feeds the T6 config: the question stage trains on all families the report is read by people.
Usage:
  python3 tools/qa_calibration.py --build-questions [--k 5] [--seed 1] [--questions FILE]      (write calibration_questions.json once)
  python3 tools/qa_calibration.py --endpoint http://127.0.0.1:8000 --model crater --k 5 --n 10 --out DIR [--questions FILE] [--seed 20261216] [--workers 8] [--timeout 900]"""
from __future__ import annotations
import argparse, json, os, random, sys, time, urllib.request, zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
DATASET = os.path.join(ROOT, "results", "crater_q_dataset_v2")
QUESTIONS = os.path.join(DATASET, "calibration_questions.json")
SYSTEM = "Reason step by step, then give your final answer in \\boxed{}."      # = T6 environment_kwargs.system_prompt (folded in front by the base wrapper)
FAMILIES = ("shot_landing", "damage", "move_outcome", "hit_column", "reach_column")
BANDS = ("easy", "medium", "hard")
GROUPS = [f"{f}/{b}" for f in FAMILIES for b in BANDS] + ["rebound"]
CUT = ("length", "max_tokens", "max_output_tokens", "abort")


EASIER_BANDS = """## Could the generator make an EASIER band cheaply? nothing built: each is under 20 lines but the report columns and the flag are all that is needed now)
| family | easier band possible | knobs (file:line in crater_q/) | rough effort |
|---|---|---|---|
| shot_landing | yes | `_aim` power/angle range families.py:45; calm scenes only (filter `abs(sc["wind"]) <= 2`, wind is a scene value read in `_shot_family` families.py:71); bazooka only (no rebound, families.py:88); wider `within` tolerances.py:15 | about 8 lines |
| damage | yes | same sampler `_shot_family` families.py:71 with `hit_bias`/`want_hit` families.py:75-83 (more direct hits); calm scenes; wider `within` tolerances.py:16 | about 8 lines |
| move_outcome | yes (easiest already = one rule fired) | rule-count weights families.py:153 `(1, 2, 3)`; walk length `randint(1, 12)` families.py:159; action shapes families.py:156 (single action only) | about 3 lines |
| hit_column | yes | keep targets the generator now drops: `too_close` families.py:201 and the `trivial_preset` test below it; reference range via `_aim` families.py:45; wider `within` tolerances.py:18 | about 5 lines |
| reach_column | yes | keep the dropped single-walk targets (`_reach_pool` families.py:~255, reason `single_walk`) and the naive-plan test; `DIST_CUTS` families.py:232, band cuts families.py:233 | about 5 lines |
Band quotas: generate.py:17 `BAND_SHARES`, generate.py:36 `band_targets`."""


def groups_of(row) -> list:
    """A row belongs to its family/band cell and, when wall-rebound, also to the `rebound` group."""
    g = [f"{row['family']}/{row['band']}"]
    if row.get("rebound"): g.append("rebound")
    return g


def clean(row) -> bool:
    """A clean answer: not a shot that leaves the map (x=out) and a prompt that fits."""
    return row["answer"] != "x=out"


def build_questions(k=5, seed=1, heldout=os.path.join(DATASET, "heldout.jsonl")) -> dict:
    from crater_q.data import load_rows
    rows = [r for r in load_rows(heldout) if clean(r)]
    rng = random.Random(f"qa-calibration|{seed}"); used = set(); out = {}
    for g in GROUPS:
        pool = [r for r in rows if g in groups_of(r)]
        rng.shuffle(pool)
        pool.sort(key=lambda r: r["id"] in used)                       # prefer questions no other group already took
        by_type = defaultdict(list)
        for r in pool: by_type[r["map_type"]].append(r)
        types = sorted(by_type); rng.shuffle(types); pick = []
        while len(pick) < k and any(by_type[t] for t in types):         # round-robin over map types: spread
            for t in types:
                if by_type[t] and len(pick) < k: pick.append(by_type[t].pop(0))
        for r in pick: used.add(r["id"])
        out[g] = [r["id"] for r in pick]
    return {"schema": "qa calibration questions v1", "seed": seed, "k": k, "source": os.path.relpath(heldout, ROOT), "groups": out,
            "note": "chosen once from the v2 held-out set, clean answers only (no x=out), spread over map types; a group may hold fewer than k questions when the held-out set has fewer"}


def grade_reply(row, reply, cut):
    try:
        from crater_q.halo_env import grade_reply as gr
        return gr(row, reply, cut)
    except ImportError:                                                  # no halo on this machine: same logic as halo_env.grade_reply
        if cut: return {"reward": 0.0, "parsed": False, "reason": "cut off by the reply cap", "cut": True, "error": False}
        from crater_q.grader import grade
        try:
            res = grade(row, reply if isinstance(reply, str) else ""); return {"reward": float(res["reward"]), "parsed": bool(res.get("parsed") is not None), "reason": res["reason"], "cut": False, "error": False}
        except Exception as e: return {"reward": 0.0, "parsed": False, "reason": f"grader error: {e}", "cut": False, "error": True}


def ask(endpoint, model, prompt, n, seed, timeout, max_tokens=4096, wrapper="chat"):
    if wrapper == "base":   # the T6 BASE wrapper as plain text on /v1/completions: system text + blank line + question + "\n\nReply:\n" (crater15/base_wrapper.build_prompt_text); the server adds ONE BOS, stop = the model's EOS, finish_reason "length" = cut
        from crater15 import base_wrapper as BW
        body = {"model": model, "prompt": BW.build_prompt_text(f"{SYSTEM}\n\n{prompt}"), "n": n, "temperature": 1.0, "top_p": 1.0, "max_tokens": max_tokens, "seed": seed}
        req = urllib.request.Request(endpoint.rstrip("/") + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r: d = json.load(r)
        return [(c.get("text") or "", c.get("finish_reason"), ((d.get("usage") or {}).get("completion_tokens") or 0) / max(1, len(d["choices"]))) for c in d["choices"]], d.get("usage") or {}
    body = {"model": model, "messages": [{"role": "user", "content": f"{SYSTEM}\n\n{prompt}"}], "n": n, "temperature": 1.0, "top_p": 1.0, "max_tokens": max_tokens, "seed": seed}
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: d = json.load(r)
    return [(c["message"].get("content") or "", c.get("finish_reason"), ((d.get("usage") or {}).get("completion_tokens") or 0) / max(1, len(d["choices"]))) for c in d["choices"]], d.get("usage") or {}


# ---- STRICT SIGNAL SET + verdict (MEASUREMENT: decides only whether a later question stage is worth the author's decision) ----------------------------------------
SIG = dict(rate_lo=0.15, rate_hi=0.85, min_mixed=5, updates=100, per_update=32, max_repeat=2)     # the author cell passes only if all three tests hold; usable only if the passing cells hold >= 3200 / 2 = 1600 TRAINING questions


def best_constant(cell_rows, pool_rows):
    """Best CONSTANT answer of a cell: every distinct answer string of the pool (training + held-out rows of the cell) is graded as the reply of EVERY question of the cell (the model's questions): exhaustive. -> (rate, answer)."""
    if not cell_rows: return 0.0, None
    best = (-1.0, None)
    for cand in sorted({r["answer"] for r in pool_rows}):
        right = sum(grade_reply(r, f"\\boxed{{{cand}}}", False)["reward"] >= 1 for r in cell_rows)
        if right / len(cell_rows) > best[0]: best = (right / len(cell_rows), cand)
    return round(best[0], 4), best[1]


def signal_set(replies, spec, held, train_rows, n=None):
    """replies: list of dicts {group, question, reward}; spec: calibration_questions.json; held {id: row}; train_rows: list of v2 training rows. Pure function (tests feed a fake report)."""
    per = defaultdict(lambda: defaultdict(list))
    for r in replies: per[r["group"]][r["question"]].append(1 if r["reward"] >= 1 else 0)
    train_by = defaultdict(list)
    for r in train_rows:
        if clean(r):
            for g in groups_of(r): train_by[g].append(r)
    cells, covered = {}, set()
    for g in GROUPS:
        qs = per.get(g, {}); tot = sum(len(v) for v in qs.values()); right = sum(sum(v) for v in qs.values()); rate = right / tot if tot else None
        mixed = sum(2 <= sum(v) <= len(v) - 2 for v in qs.values())
        crows = [held[q] for q in qs if q in held]; pool = crows + [r for r in held.values() if g in groups_of(r)] + train_by.get(g, [])
        cr, cans = best_constant(crows, pool) if rate is not None else (None, None)
        a = rate is not None and SIG["rate_lo"] <= rate <= SIG["rate_hi"]; b = mixed >= SIG["min_mixed"]; c = rate is not None and cr is not None and rate > cr
        cells[g] = {"questions": len(qs), "answers": tot, "solve_rate": None if rate is None else round(rate, 4), "mixed_questions_2_to_n-2": mixed, "best_constant_rate": cr, "best_constant_answer": cans,
                    "margin_over_constant": None if rate is None or cr is None else round(rate - cr, 4), "rate_in_15_85": a, "mixed_ge_5": b, "beats_constant": c, "pass": bool(a and b and c), "train_questions": len(train_by.get(g, []))}
        if cells[g]["pass"]: covered |= {r["id"] for r in train_by.get(g, [])}
    need = SIG["updates"] * SIG["per_update"] // SIG["max_repeat"]; passing = [g for g, v in cells.items() if v["pass"]]
    usable = len(covered) >= need
    verdict = (f"VERDICT: {'USABLE' if usable else 'NOT USABLE (question branch stays dropped)'}: {len(passing)} passing cells {passing}, {len(covered)} v2 training questions covered, "
               f"needed >= {need} ({SIG['updates']} updates x {SIG['per_update']} = {SIG['updates'] * SIG['per_update']} draws, no question more than {SIG['max_repeat']}x)")
    return {"verdict": verdict, "usable": usable, "passing_cells": passing, "train_questions_covered": len(covered), "train_questions_needed": need, "criteria": SIG, "cells": cells}


def signal_md(ss):
    L = [ss["verdict"], "", "Strict criteria per family/band cell: (a) solve rate 15%-85%, (b) >= 5 questions MIXED (2..n-2 right), (c) rate BEATS the best constant answer (exhaustive over the cell's pool). No ramp bands.", "",
         "| cell | questions | solve rate | mixed | best constant (rate) | margin | a | b | c | PASS | train questions |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g, v in ss["cells"].items():
        L.append(f"| {g} | {v['questions']} | {v['solve_rate']} | {v['mixed_questions_2_to_n-2']} | {v['best_constant_rate']} ({v['best_constant_answer']}) | {v['margin_over_constant']} | {'y' if v['rate_in_15_85'] else 'n'} | {'y' if v['mixed_ge_5'] else 'n'} | {'y' if v['beats_constant'] else 'n'} | {'PASS' if v['pass'] else '-'} | {v['train_questions']} |")
    return L


def load_signal_inputs():
    from crater_q.data import load_rows
    return {r["id"]: r for r in load_rows(os.path.join(DATASET, "heldout.jsonl"))}, load_rows(os.path.join(DATASET, "train.jsonl"))


def analyze_dir(d, qfile=QUESTIONS):
    """Apply the strict signal set to a finished calibration dir (replies.jsonl): writes signal_set.json + signal_set.md there. Used for the BASE calibration dry check."""
    spec = json.load(open(qfile)); held, train = load_signal_inputs()
    replies = [json.loads(l) for l in open(os.path.join(d, "replies.jsonl"))]
    ss = signal_set(replies, spec, held, train); json.dump(ss, open(os.path.join(d, "signal_set.json"), "w"), indent=1)
    open(os.path.join(d, "signal_set.md"), "w").write("\n".join(["# Strict signal set)", ""] + signal_md(ss)) + "\n"); return ss


def run(endpoint, model, qfile, n, out, seed=20261216, workers=8, timeout=900, k=None, train_rows=None, wrapper="chat"):
    from crater_q.data import load_rows
    spec = json.load(open(qfile)); held = {r["id"]: r for r in load_rows(os.path.join(ROOT, spec["source"]))}
    os.makedirs(out, exist_ok=True)
    jobs = [(g, i, qid) for g, ids in spec["groups"].items() for i, qid in enumerate(ids[:k] if k else ids)]
    def one(job):
        g, i, qid = job; row = held[qid]
        t1 = time.time()
        try:
            reps, usage = ask(endpoint, model, row["prompt"], n, seed + zlib.crc32(qid.encode()) % 100000, timeout, wrapper=wrapper)
        except Exception as e:
            return job, None, str(e)
        dt = time.time() - t1
        res = []
        for j, (txt, fin, ntok) in enumerate(reps):
            gr = grade_reply(row, txt, fin in CUT)
            res.append({"group": g, "question": qid, "sample": j, "finish": fin, "tokens": ntok, "request_s": round(dt, 2), "reward": gr["reward"], "parsed": gr["parsed"], "cut": gr["cut"], "error": gr["error"], "reason": gr["reason"], "reply": txt})
        return job, res, None
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex: results = list(ex.map(one, jobs))
    rep, fails = defaultdict(list), []
    with open(os.path.join(out, "replies.jsonl"), "w") as f:
        for job, res, err in results:
            if res is None: fails.append({"group": job[0], "question": job[2], "error": err}); continue
            for r in res: f.write(json.dumps(r) + "\n"); rep[job[0]].append(r)
    report = {"model": model, "endpoint": endpoint, "wrapper": wrapper, "n": n, "seed": seed, "sampling": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 4096}, "seconds": round(time.time() - t0, 1), "failed_requests": fails,
              "k_requested": k, "group_sizes": {g: len(spec["groups"].get(g, [])) for g in GROUPS}, "groups": {}}
    sizes = [v for v in report["group_sizes"].values()]
    report["min_group_size"] = min(sizes) if sizes else 0; report["k_used"] = min([k or 10 ** 9] + sizes) if sizes else 0
    by_fam, by_band = defaultdict(list), defaultdict(list)
    def stats(rs):
        qs = defaultdict(list)
        for r in rs: qs[r["question"]].append(r["reward"])
        right, tot, nq = sum(r["reward"] >= 1 for r in rs), len(rs), len(qs)
        mixed = sum(0 < sum(x >= 1 for x in v) < len(v) for v in qs.values()); allr = sum(all(x >= 1 for x in v) for v in qs.values()); allw = sum(not any(x >= 1 for x in v) for v in qs.values())
        sh = lambda a: round(a / nq, 4) if nq else None
        return {"questions": nq, "answers": tot, "right": right, "right_of": f"{right}/{tot}", "right_rate": round(right / tot, 4) if tot else None, "questions_with_a_right": sum(any(x >= 1 for x in v) for v in qs.values()),
                "mixed_questions": mixed, "mixed_share": sh(mixed), "all_wrong_share": sh(allw), "all_right_share": sh(allr),
                "cut_share": round(sum(r["cut"] for r in rs) / tot, 4) if tot else None, "unparsable_share": round(sum((not r["parsed"]) and not r["cut"] for r in rs) / tot, 4) if tot else None,
                "mean_tokens": round(sum(r["tokens"] or 0 for r in rs) / tot, 1) if tot else None,
                "request_seconds_sum": round(sum({r["question"]: r.get("request_s", 0) for r in rs}.values()), 1) if tot else None}
    for g in GROUPS:
        rs = rep.get(g, []); st = stats(rs); right, tot = st["right"], st["answers"]
        st["status"] = "no_questions" if not spec["groups"].get(g) else "no_data" if not tot else "no_signal" if right == 0 else "all_right" if right == tot else "signal"
        report["groups"][g] = st
        if g != "rebound":
            f, b = g.split("/"); by_fam[f] += rs; by_band[b] += rs
    from crater_q.groups import has_signal
    for g, st in report["groups"].items():           # does an EASIER band of the same family have signal (a ramp)? (rebound = a hard band of its families)
        if g == "rebound": st["easier_band_signal"] = any(has_signal(report["groups"].get(f"{f}/{b}")) for f in ("shot_landing", "damage", "hit_column") for b in ("easy", "medium"))
        else:
            f, b = g.split("/"); st["easier_band_signal"] = any(has_signal(report["groups"].get(f"{f}/{e}")) for e in BANDS[:BANDS.index(b)]) if b != "easy" else None
    report["by_family"] = {f: stats(by_fam[f]) for f in FAMILIES if by_fam.get(f)}
    for f, st in report["by_family"].items(): st["ramp_from_easy"] = has_signal(report["groups"].get(f"{f}/easy")); st["any_band_signal"] = any(has_signal(report["groups"].get(f"{f}/{b}")) for b in BANDS)
    report["by_band"] = {b: stats(by_band[b]) for b in BANDS if by_band.get(b)}
    allr = [r for rs in rep.values() for r in rs]
    try: held2, train2 = load_signal_inputs(); report["signal_set"] = signal_set(allr, spec, held2, train2, n)      # strict signal set + verdict line
    except Exception as e: report["signal_set"] = {"verdict": f"VERDICT: NOT USABLE (signal set could not be computed: {e})", "usable": False, "cells": {}}
    json.dump(report, open(os.path.join(out, "calibration_report.json"), "w"), indent=1)
    row = lambda name, v: f"| {name} | {v['questions']} | {v['right_of']} | {v['right_rate']} | {v['mixed_share']} | {v['all_wrong_share']} | {v['all_right_share']} | {v['cut_share']} | {v['unparsable_share']} | {v['mean_tokens']} |"
    head = ["| | questions | right of K*N | solve rate | mixed (some right, some wrong) | all wrong | all right | cut share | unparsable | mean tokens |", "|---|---|---|---|---|---|---|---|---|---|"]
    head_g = [head[0] + " status | easier band has signal |", head[1] + "---|---|"]; head_f = [head[0] + " ramp from easy / any band with signal |", head[1] + "---|"]
    md = [f"# QA calibration: {model}", "", report["signal_set"]["verdict"], "", f"n={n} answers per question, K used = {report['k_used']} per group (requested {k}; smallest group has {report['min_group_size']} held-out questions), T 1.0, top-p 1.0, cap 4096, seed {seed}, {report['seconds']} s. "
          "Questions come from the HELD-OUT set only. MEASUREMENT: nothing is skipped or re-weighted from this table unless `tools/make_kept_bands.py` is run and the T6 filter flag is set by the author.", "", "## per group (family/band, rebound)", ""] + head_g
    md += [row(g, v) + f" {v['status']} | {'n/a' if v['easier_band_signal'] is None else 'yes' if v['easier_band_signal'] else 'no'} |" for g, v in report["groups"].items()]
    md += ["", "## per family (ramp = the easiest band has signal)", ""] + head_f + [row(f, v) + f" {'yes' if v['ramp_from_easy'] else 'no'} / {'yes' if v['any_band_signal'] else 'no'} |" for f, v in report["by_family"].items()] + ["", "## per difficulty band", ""] + head + [row(b, v) for b, v in report["by_band"].items()]
    md += ["", "## strict signal set)", ""] + (signal_md(report["signal_set"]) if report["signal_set"].get("cells") else [report["signal_set"]["verdict"]])
    md += ["", EASIER_BANDS]
    if fails: md += ["", f"FAILED requests: {len(fails)} (see calibration_report.json)"]
    open(os.path.join(out, "calibration_report.md"), "w").write("\n".join(md) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build-questions", action="store_true"); ap.add_argument("--questions", default=QUESTIONS)
    ap.add_argument("--endpoint"); ap.add_argument("--model"); ap.add_argument("--k", type=int, default=5); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=None); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--analyze", help="DIR with replies.jsonl: write signal_set.json/.md there (strict criteria) and print the verdict; no server needed")
    ap.add_argument("--wrapper", choices=["chat", "base"], default="chat", help="chat = /v1/chat/completions (server applies a chat template); base = /v1/completions with the T6 base wrapper text")
    a = ap.parse_args(argv)
    if a.analyze: ss = analyze_dir(a.analyze, a.questions); print(ss["verdict"]); return 0
    if a.build_questions:
        q = build_questions(a.k, a.seed if a.seed is not None else 1); json.dump(q, open(a.questions, "w"), indent=1)
        print(a.questions, {g: len(v) for g, v in q["groups"].items()}); return 0
    if not (a.endpoint and a.model and a.out): ap.error("--endpoint, --model and --out are required")
    rep = run(a.endpoint, a.model, a.questions, a.n, a.out, a.seed if a.seed is not None else 20261216, a.workers, a.timeout, k=a.k, wrapper=a.wrapper)
    print(open(os.path.join(a.out, "calibration_report.md")).read()); return 1 if rep["failed_requests"] else 0


if __name__ == "__main__": sys.exit(main())
