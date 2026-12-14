"""Build items.jsonl for probe 'transfer-v3' = transfer-v2 with T3 REPLACED by a seeded, stratified sample of shared external sets.

    python3 -I generate.py                         # deterministic from SEED, the cached datasets (fetch.py) and items_v2.jsonl
    python3 generate.py --exclude MATH-500:2 ...   # base-run gate: drop a source for this size and refill from the others (same seed rule)

T1, T2, T4 are copied byte-for-byte from transfer-v2 (items_v2.jsonl, same ids, same tags).  The old T3 (30 least-saturated old-probe items) is kept in
legacy_t3.jsonl and its results are 'legacy' rows.  New T3 (30): MIX below, seed rule random.Random(f"{SEED}-<source>[-L<level>]").
Prompts follow the SPIRAL-style template (see MATH_PROMPT / MC_PROMPT below); only the boxed content is scored (mathcheck.py)."""
import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cache", "pylib"))
SEED = 20261205
VERSION = "transfer-v3"
MIX = [("MATH-500", 12), ("GSM8K", 10), ("AMC23", 5), ("AIME24", 3)]            # a gated source was removed from T3 (licence / contamination); see README
REFILL_ORDER = ["MATH-500", "GSM8K", "AMC23", "AIME24"]            # readable-first order for refills
_LEAD = "Please reason step by step, and "
_TAIL = " Question: {q}"
MATH_PROMPT = _LEAD + "put your final answer within \\boxed{{}}." + _TAIL
MC_PROMPT = _LEAD + "answer with \\boxed{{LETTER}} (the letter of the correct option)." + _TAIL
K, CAP = 4, 1024


def _parquet(name):
    import pyarrow.parquet as pq
    return pq.read_table(os.path.join(HERE, "cache", name)).to_pylist()


def pools():
    P = {}
    m = [json.loads(l) for l in open(os.path.join(HERE, "cache", "math500.jsonl"))]
    P["MATH-500"] = [{"key": x["unique_id"].replace("/", "_").replace(".json", ""), "q": x["problem"], "a": x["answer"], "grader": "math_equiv",
                      "meta": {"subject": x["subject"], "level": x["level"]}} for x in m]
    g = _parquet("gsm8k_test.parquet")
    P["GSM8K"] = [{"key": f"{i:04d}", "q": x["question"], "a": x["answer"].split("####")[-1].strip().replace(",", ""), "grader": "math_equiv", "meta": {}} for i, x in enumerate(g)]
    P["AMC23"] = [{"key": str(x["id"]), "q": x["question"], "a": str(int(x["answer"])) if float(x["answer"]).is_integer() else str(x["answer"]), "grader": "math_equiv", "meta": {"url": x["url"]}}
                  for x in _parquet("amc23.parquet")]
    P["AIME24"] = [{"key": str(x["id"]), "q": x["problem"], "a": re.sub(r"^\\boxed\{(.*)\}$", r"\1", x["solution"].strip()), "grader": "math_equiv", "meta": {"url": x["url"]}}
                   for x in _parquet("aime24.parquet")]
    return P


def pick(P, source, n, taken):
    """n items of `source` not in `taken`; MATH-500 is spread over levels 1-5 (n // 5 each, the rest from random levels)."""
    pool = [x for x in P[source] if (source, x["key"]) not in taken]
    if source == "MATH-500":
        out, per = [], n // 5
        for lvl in range(1, 6):
            rng = random.Random(f"{SEED}-MATH-500-L{lvl}")
            cand = [x for x in pool if x["meta"]["level"] == lvl]
            out += rng.sample(cand, min(per, len(cand)))
        left = [x for x in pool if x not in out]
        out += random.Random(f"{SEED}-MATH-500-rest").sample(left, n - len(out)) if len(out) < n else []
        return out
    return random.Random(f"{SEED}-{source}").sample(pool, min(n, len(pool)))


def build(exclude=(), mix_override=None):
    """exclude: iterable of source names dropped for this run (base-run gate); their slots are refilled from the other sources in REFILL_ORDER."""
    P = pools(); mix = dict(mix_override) if mix_override else {s: n for s, n in MIX if s not in set(exclude)}
    short = 0 if mix_override else sum(n for s, n in MIX if s in set(exclude))
    i = 0
    while short > 0:
        s = [x for x in REFILL_ORDER if x in mix][i % len(mix)]
        mix[s] += 1; short -= 1; i += 1
    t3 = []
    for s, n in MIX_ORDER(mix):
        for x in pick(P, s, n, set()):
            q = x["q"]
            body = MC_PROMPT.format(q=q) if x["grader"] == "mcq_boxed" else MATH_PROMPT.format(q=q)
            t3.append({"id": f"t3-{s.lower().replace('-', '')}-{x['key']}", "tier": "T3", "pair_id": None, "source": s, "prompt": body, "answer": x["a"], "grader": x["grader"],
                       "meta": x["meta"], "tolerance": None, "k": K, "max_tokens": CAP, "seed": SEED, "version": VERSION})
    return t3


def MIX_ORDER(mix):
    return [(s, mix[s]) for s, _ in MIX if s in mix]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--exclude", nargs="*", default=[]); ap.add_argument("--out", default=os.path.join(HERE, "items.jsonl")); 
    a = ap.parse_args()
    v2 = [json.loads(l) for l in open(os.path.join(HERE, "items_v2.jsonl"))]
    keep = [i for i in v2 if i["tier"] != "T3"]
    for it in keep:
        it["version"] = VERSION
    t3 = build(a.exclude)
    with open(a.out, "w") as f:
        for it in keep + t3:
            f.write(json.dumps(it, sort_keys=True) + "\n")
    with open(os.path.join(HERE, "legacy_t3.jsonl"), "w") as f:
        for it in v2:
            if it["tier"] == "T3":
                f.write(json.dumps(it, sort_keys=True) + "\n")
    from collections import Counter
    print(len(keep) + len(t3), dict(Counter(i["tier"] for i in keep + t3)), dict(Counter(i["source"] for i in t3)))


if __name__ == "__main__":
    main()
