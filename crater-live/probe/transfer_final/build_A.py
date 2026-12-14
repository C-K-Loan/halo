"""transfer-final PART A (shared benchmarks, 500 items). Seeded, pinned, reproducible. Needs pyarrow (the scratch venv python).
  python build_A.py            builds items_A.jsonl (LOCAL ONLY), ids_A.json (public), sources_A.json
Mix: MATH-500 200 (40 per level 1-5), GSM8K 150, MMLU-Pro 80 (STEM-leaning: math, physics, chemistry, engineering, computer science, biology),
AMC23 40 (all), AIME24 30 (all). GPQA-Diamond is OUT (pending the author). Sampling: random.Random(f"20261206-<source>[-<stratum>]"), sorted by key for the output order.
Source files are reused from ../transfer_v3/cache (pinned there, sha in ../transfer_v3/sources.json); MMLU-Pro is fetched here."""
import hashlib, json, os, random, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.join(HERE, "..", "transfer_v3")
sys.path.insert(0, V3)
import generate as g3                                   # pools() for MATH-500 / GSM8K / AMC23 / AIME24 (same item construction as v3)
SEED = "20261206"; VERSION = "transfer-final"
MMLU_STEM = {"math": 14, "physics": 14, "chemistry": 13, "engineering": 13, "computer science": 13, "biology": 13}     # 80
MATH_PROMPT, MC_PROMPT = g3.MATH_PROMPT, g3.MC_PROMPT
MAXTOK = 4096          # PROPOSAL (SPIRAL does not state its eval max; its repo uses 4096 for games); decision for the author
K = {"AMC23": 8, "AIME24": 8}                              # avg@8 default for the small sets (SPIRAL: avg@32); 1 elsewhere (pass@1)

def mmlu_pool():
    import pyarrow.parquet as pq
    path = os.path.join(HERE, "cache", "mmlu_pro_test.parquet")
    meta = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/TIGER-Lab/MMLU-Pro", timeout=60))
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro/resolve/{meta['sha']}/data/test-00000-of-00001.parquet", path)
    rows = pq.read_table(path).to_pylist()
    pool = []
    for x in rows:
        opts = "\n".join(f"{'ABCDEFGHIJ'[i]}. {o}" for i, o in enumerate(x["options"]))
        pool.append({"key": str(x["question_id"]), "q": f"{x['question'].strip()}\n\nOptions:\n{opts}", "a": x["answer"].strip().upper(), "grader": "mcq_boxed",
                     "meta": {"category": x["category"], "src": x["src"], "n_options": len(x["options"])}})
    src = {"repo": "TIGER-Lab/MMLU-Pro", "commit": meta["sha"], "file": "data/test-00000-of-00001.parquet", "licence": (meta.get("cardData") or {}).get("license"),
           "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "bytes": os.path.getsize(path), "items_total": len(rows), "local": "cache/mmlu_pro_test.parquet"}
    return pool, src

def pick(pool, n, tag):
    pool = sorted(pool, key=lambda x: x["key"]); r = random.Random(f"{SEED}-{tag}")
    return sorted(r.sample(pool, n) if n < len(pool) else pool, key=lambda x: x["key"])

def build():
    P = g3.pools(); mm, mm_src = mmlu_pool(); chosen = []
    for lvl in range(1, 6): chosen += [("MATH-500", x, f"L{lvl}") for x in pick([x for x in P["MATH-500"] if x["meta"]["level"] == lvl], 40, f"MATH-500-L{lvl}")]
    chosen += [("GSM8K", x, "") for x in pick(P["GSM8K"], 150, "GSM8K")]
    for cat, n in MMLU_STEM.items(): chosen += [("MMLU-Pro", x, cat) for x in pick([x for x in mm if x["meta"]["category"] == cat], n, f"MMLU-Pro-{cat}")]
    chosen += [("AMC23", x, "") for x in P["AMC23"]] + [("AIME24", x, "") for x in P["AIME24"]]
    items = []
    for s, x, stratum in chosen:
        body = (MC_PROMPT if x["grader"] == "mcq_boxed" else MATH_PROMPT).format(q=x["q"])
        items.append({"id": f"tf-{s.lower().replace('-', '')}-{x['key']}".replace(" ", "_"), "part": "A", "source": s, "stratum": stratum, "prompt": body, "answer": x["a"], "grader": x["grader"],
                      "meta": x["meta"], "k": K.get(s, 1), "max_tokens": MAXTOK, "seed": SEED, "version": VERSION})
    return items, mm_src

if __name__ == "__main__":
    items, mm_src = build()
    assert len({i["id"] for i in items}) == len(items) == 500, len(items)
    with open(os.path.join(HERE, "items_A.jsonl"), "w") as f:
        for i in items: f.write(json.dumps(i) + "\n")
    ids = {"version": VERSION, "part": "A", "seed": SEED, "n": len(items), "note": "ids + loader (load_items.py) for the public repo; plaintext items_A.jsonl is local-only (MATH parent set / takedown-affected)",
           "ids": {s: [i["id"] for i in items if i["source"] == s] for s in dict.fromkeys(i["source"] for i in items)}}
    json.dump(ids, open(os.path.join(HERE, "ids_A.json"), "w"), indent=1)
    v3 = json.load(open(os.path.join(V3, "sources.json")))
    srcs = {k: {kk: vv for kk, vv in v.items() if kk != "local"} | {"local": "../transfer_v3/" + v["local"]} for k, v in v3.items() if k != "GPQA-Diamond"}
    srcs["MMLU-Pro"] = mm_src
    json.dump({"seed": SEED, "sources": srcs, "mix": {"MATH-500": "200 (40 per level)", "GSM8K": 150, "MMLU-Pro": f"80 {MMLU_STEM}", "AMC23": "40 (all)", "AIME24": "30 (all)"}, "left_out": "GPQA-Diamond (gated; pending the author)"},
              open(os.path.join(HERE, "sources_A.json"), "w"), indent=1)
    from collections import Counter
    print(Counter(i["source"] for i in items), Counter(i["grader"] for i in items))
