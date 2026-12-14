"""transfer-final PART B (most similar: external physics benchmarks, 250 items). Seeded; needs pyarrow (scratch venv python).
Sources (all pinned in sources_B.json): JEEBench physics (MIT), PHYSICS en (MIT), OlympiadBench OE_TO_physics_en_COMP (Apache-2.0), IPhO numeric validation set of Sim2Reason (no licence declared).
Eligible items = NUMERIC answers (gold parses to a number) or MULTIPLE CHOICE; symbolic-expression, equation, multi-part, T/F and open-ended items are EXCLUDED and counted in sources_B.json.
Allocation: the 250 slots are split PROPORTIONAL to each source's eligible pool size (largest remainder), then a seeded sample (random.Random('20261206-B-<source>')) is drawn."""
import ast, hashlib, json, os, random, re, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import physcheck
SEED = "20261206"; N = 250; MAXTOK = 4096
CACHE = lambda f: os.path.join(HERE, "cache", f)
L = lambda v: v if isinstance(v, list) else ast.literal_eval(v)
PROMPT_NUM = "Please reason step by step, and put your final answer within \\boxed{{}}. Give the final answer as a single number (units optional; only the number is graded). Question: {q}"
PROMPT_MC = "Please reason step by step, and put your final answer within \\boxed{{LETTER}} (the letter{plural} of the correct option{plural}). Question: {q}"

def jee():
    out = []
    for j in json.load(open(CACHE("jeebench_test.json"))):
        if j["subject"] != "phy": continue
        key = f"{j['description'].replace(' ', '')}-{j['index']}".replace("/", "_"); q = j["question"].strip()
        if j["type"] in ("MCQ", "MCQ(multiple)"):
            multi = j["type"] == "MCQ(multiple)"
            out.append({"key": key, "prompt": PROMPT_MC.format(q=q, plural="s" if multi else ""), "answer": "".join(sorted(j["gold"])), "grader": "phys_mcq", "qtype": "mcq-multi" if multi else "mcq"})
        else:
            out.append({"key": key, "prompt": PROMPT_NUM.format(q=q), "answer": float(j["gold"]), "grader": "phys_numeric", "qtype": "numeric", "tol_abs": 0.005 if j["type"] == "Numeric" else 0.0, "tol_rel": 0.0})
    return out

def physics():
    out = []
    for p in (json.loads(l) for l in open(CACHE("physics_test.jsonl"))):
        if p["language"] != "en": continue
        a, t = L(p["answer"]), L(p["answer_type"])
        if not (len(a) == 1 and len(a[0]) == 1 and len(t) == 1): continue
        g = str(a[0][0])
        if t[0] == "MCQ":
            ls = physcheck.letters(re.sub(r"\\boxed\{(.*)\}", r"\1", g))
            if ls: out.append({"key": f"{int(p['id']):04d}", "prompt": PROMPT_MC.format(q=p["question"].strip(), plural="s" if len(ls) > 1 else ""), "answer": "".join(sorted(ls)), "grader": "phys_mcq", "qtype": "mcq-multi" if len(ls) > 1 else "mcq", "meta": {"domain": p["domain"]}})
        elif t[0] == "Numerical":
            v = physcheck.to_number(g)
            if v is not None: out.append({"key": f"{int(p['id']):04d}", "prompt": PROMPT_NUM.format(q=p["question"].strip()), "answer": v, "grader": "phys_numeric", "qtype": "numeric", "tol_abs": 0.0, "tol_rel": 0.01, "meta": {"domain": p["domain"]}})
    return out

def olympiad():
    import pyarrow.parquet as pq
    out = []
    for o in pq.read_table(CACHE("olympiad_oe_to_physics_en_comp.parquet")).to_pylist():
        fa = L(o["final_answer"])
        if len(fa) != 1 or o["answer_type"] != "Numerical" or o["is_multiple_answer"] in ("True", True): continue
        v = physcheck.to_number(fa[0])
        if v is None: continue
        try: err = float(o["error"]) if o["error"] else 0.0
        except ValueError: err = 0.0
        q = (o["context"].strip() + "\n\n" if o["context"] and o["context"] != "None" else "") + o["question"].strip()
        out.append({"key": str(o["id"]), "prompt": PROMPT_NUM.format(q=q), "answer": v, "grader": "phys_numeric", "qtype": "numeric", "tol_abs": err, "tol_rel": 0.0, "meta": {"subfield": o["subfield"], "unit": o["unit"]}})
    return out

def ipho():
    import pyarrow.parquet as pq
    out = []
    for r in pq.read_table(CACHE("ipho_numeric_validation.parquet")).to_pylist():
        v = physcheck.to_number(r["reward_model"]["ground_truth"]); q = r["prompt"][0]["content"].strip()
        if v is None: continue
        out.append({"key": f"{int(r['extra_info']['index']):03d}", "prompt": PROMPT_NUM.format(q=q), "answer": v, "grader": "phys_numeric", "qtype": "numeric", "tol_abs": 0.0, "tol_rel": 0.01})
    return out

SOURCES = {  # name -> (loader, repo, commit, file, licence)
    "JEEBench-physics": (jee, "daman1209arora/jeebench", "d070d1113c", "test.json", "mit (HF card)"),
    "PHYSICS-en": (physics, "desimfj/PHYSICS", "6479757368", "data/test.jsonl", "mit (HF card)"),
    "OlympiadBench-physics": (olympiad, "Hothan/OlympiadBench", "91184b5213", "OlympiadBench/OE_TO_physics_en_COMP/OE_TO_physics_en_COMP.parquet", "apache-2.0 (HF card)"),
    "IPhO": (ipho, "asatpath/Sim2Reason-Data", "5b4039c6b6", "ipho_numeric_validation.parquet", "NONE declared on the HF dataset; underlying IPhO problems are (c) the IPhO organisers; the 77-item filter is Sim2Reason's"),
}
FILES = {"JEEBench-physics": "jeebench_test.json", "PHYSICS-en": "physics_test.jsonl", "OlympiadBench-physics": "olympiad_oe_to_physics_en_comp.parquet", "IPhO": "ipho_numeric_validation.parquet"}

def allocate(sizes, n=N):
    tot = sum(sizes.values()); q = {k: n * v / tot for k, v in sizes.items()}; a = {k: int(x) for k, x in q.items()}
    for k in sorted(q, key=lambda k: q[k] - a[k], reverse=True)[: n - sum(a.values())]: a[k] += 1
    return a

def build():
    pools = {s: v[0]() for s, v in SOURCES.items()}; alloc = allocate({s: len(p) for s, p in pools.items()}); items = []
    for s, pool in pools.items():
        pool = sorted(pool, key=lambda x: x["key"]); pick = sorted(random.Random(f"{SEED}-B-{s}").sample(pool, alloc[s]), key=lambda x: x["key"])
        for x in pick:
            it = {"id": f"tf-b-{s.lower().replace('-', '_')}-{x['key']}", "part": "B", "source": s, "qtype": x["qtype"], "prompt": x["prompt"], "answer": x["answer"], "grader": x["grader"],
                  "k": 1, "max_tokens": MAXTOK, "seed": SEED, "version": "transfer-final"}
            for f in ("tol_abs", "tol_rel", "meta"):
                if f in x: it[f] = x[f]
            items.append(it)
    return items, pools, alloc

if __name__ == "__main__":
    from collections import Counter
    items, pools, alloc = build()
    assert len(items) == N and len({i["id"] for i in items}) == N
    with open(os.path.join(HERE, "items_B.jsonl"), "w") as f:
        for i in items: f.write(json.dumps(i) + "\n")
    json.dump({"version": "transfer-final", "part": "B", "seed": SEED, "n": N, "note": "ids + loader for the public repo; plaintext items_B.jsonl is local-only until the licence report is settled",
               "ids": {s: [i["id"] for i in items if i["source"] == s] for s in SOURCES}}, open(os.path.join(HERE, "ids_B.json"), "w"), indent=1)
    src = {}
    for s, (fn, repo, commit, f, lic) in SOURCES.items():
        p = CACHE(FILES[s]); src[s] = {"repo": repo, "commit": commit, "file": f, "licence": lic, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "bytes": os.path.getsize(p), "local": "cache/" + FILES[s],
                                       "eligible_pool": len(pools[s]), "eligible_by_type": dict(Counter(x["qtype"] for x in pools[s])), "allocated": alloc[s], "sampled_by_type": dict(Counter(i["qtype"] for i in items if i["source"] == s))}
    json.dump({"seed": SEED, "rule": "numeric or multiple-choice only; proportional to eligible pool size", "sources": src}, open(os.path.join(HERE, "sources_B.json"), "w"), indent=1)
    for s, d in src.items(): print(s, d["eligible_pool"], d["eligible_by_type"], "->", d["allocated"], d["sampled_by_type"])
