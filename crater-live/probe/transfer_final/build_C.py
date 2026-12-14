"""transfer-final PART C = the missing near-transfer items of the Crater Eval 1,275 set + the MATH-500 top-up (card 29 / crater-eval.md "Proposed final set").
  /path/to/venv/bin/python -I build_C.py       builds items_C.jsonl (LOCAL ONLY), ids_C.json (public), sources_C.json, adjust_1275.json
Contents of items_C.jsonl (all part "C", k=1, max_tokens 4096, same prompt wrappers as Part A):
  Reasoning Gym 250   8 grid/simulation tasks (31 each, 32 for the first two in TASKS), procedural, generated from fixed seeds with reasoning-gym==0.1.25 (Apache-2.0)
  SpatialEval  125    text mode (tqa config), Spatial-Map 42 / Maze-Nav 42 / Spatial-Grid 41, seeded sample of the pinned parquet (no licence declared -> ids only)
  ACPBench     125    MCQ test split, applicability (acp_app_mcq) 63 + progression (acp_prog_mcq) 62, seeded sample (CDLA-Permissive-2.0)
  MATH-500 +50        top-up so MATH-500 = 250: drawn from the 300 items NOT in items_A, level mix proportional to the remaining pool (level 1 has only 43 items, 40 already used: a 50-per-level design is impossible)
adjust_1275.json    GSM8K 150 -> 125: the 25 items to DROP from items_A (seeded), recorded here instead of editing items_A.jsonl.
Seeds: random.Random(f"20261206-<tag>"); Reasoning Gym dataset seed = 20261206 + task index. Dedup: no two items (A, B, C) share a prompt."""
import hashlib, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.join(HERE, "..", "transfer_v3")
sys.path.insert(0, V3); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import generate as g3
SEED, VERSION, MAXTOK = "20261206", "transfer-final", 4096
MATH_PROMPT, MC_PROMPT = g3.MATH_PROMPT, g3.MC_PROMPT
RG_VERSION = "0.1.25"
# (task, items, config). Library defaults except the three tasks whose defaults are very hard for a 3B model at a 4,096 cap (OPEN DECISION: 'easy configuration' is our choice, not published).
TASKS = [("game_of_life", 32, {}), ("game_of_life_halting", 32, {}), ("rotten_oranges", 31, {"min_n": 5, "max_n": 12}),
         ("sokoban", 31, {"min_w": 5, "min_h": 5, "max_w": 7, "max_h": 7, "min_boxes": 1, "max_boxes": 3, "max_depth": 30}),
         ("rush_hour", 31, {"min_moves": 1, "max_moves": 15}), ("arc_1d", 31, {}), ("rotate_matrix", 31, {}), ("manipulate_matrix", 31, {})]
SPATIAL = {"spatialmap": ("Spatial-Map", 42), "mazenav": ("Maze-Nav", 42), "spatialgrid": ("Spatial-Grid", 41)}
ACP = {"app": ("applicability", 63), "prog": ("progression", 62)}
MATH_EXTRA = 50

def rush_solution(board_config):
    """Shortest move string for a Rush Hour board (BFS over piece positions). Used only to store a gold answer for the self-score test."""
    import copy
    from reasoning_gym.games.rush_hour import Board
    b0 = Board(board_config); start = tuple(p.position for p in b0._pieces)
    seen = {start}; queue = [(b0, [])]
    while queue:
        nxt = []
        for b, path in queue:
            if b.solved: return " ".join(path)
            for i, p in enumerate(b._pieces):
                if p.fixed: continue
                for d in (-1, 1):
                    c = copy.deepcopy(b); c.move(chr(65 + i), d)
                    key = tuple(q.position for q in c._pieces)
                    if key not in seen:
                        seen.add(key); nxt.append((c, path + [f"{chr(65 + i)}{'+' if d > 0 else '-'}1"]))
        queue = nxt
    return None

def build_rg():
    import reasoning_gym as rg
    out = []; seen_q = set()
    for ti, (task, n, cfg) in enumerate(TASKS):
        ds = rg.create_dataset(task, size=n * 4, seed=int(SEED) + ti, **cfg); got = 0
        for idx in range(len(ds)):
            e = ds[idx]
            if e["question"] in seen_q: continue
            if ds.score_answer("zzz 7 qq", e) == 1.0 and task != "game_of_life_halting": continue     # degenerate item (e.g. a Sokoban board that starts solved): junk would score 1
            seen_q.add(e["question"])
            ans = e["answer"] if e["answer"] is not None else rush_solution(e["metadata"]["board_config"])
            if ans is None: continue
            out.append({"id": f"tf-rg-{task}-{idx:03d}", "part": "C", "source": "Reasoning-Gym", "stratum": task, "prompt": MATH_PROMPT.format(q=e["question"]), "answer": str(ans), "grader": "rg_score",
                        "meta": {"task": task, "config": cfg, "dataset_seed": int(SEED) + ti, "index": idx, "reasoning_gym": RG_VERSION, "entry": {"question": e["question"], "answer": e["answer"], "metadata": e["metadata"]}},
                        "k": 1, "max_tokens": MAXTOK, "seed": SEED, "version": VERSION})
            got += 1
            if got == n: break
        assert got == n, (task, got)
    return out

def sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()

def build_spatial():
    import pyarrow.parquet as pq
    path = os.path.join(HERE, "cache", "spatialeval", "tqa_test.parquet"); rows = pq.read_table(path).to_pylist(); out = []
    for pre, (name, n) in SPATIAL.items():
        pool = sorted([r for r in rows if r["id"].startswith(pre + ".")], key=lambda r: r["id"])
        for r in sorted(random.Random(f"{SEED}-SpatialEval-{pre}").sample(pool, n), key=lambda r: r["id"]):
            out.append({"id": f"tf-spatialeval-{r['id']}", "part": "C", "source": "SpatialEval-text", "stratum": name, "prompt": MC_PROMPT.format(q=r["text"].strip()), "answer": r["oracle_option"].strip().upper(),
                        "grader": "mcq_boxed", "meta": {"task": name, "oracle_answer": r["oracle_answer"]}, "k": 1, "max_tokens": MAXTOK, "seed": SEED, "version": VERSION})
    return out

def build_acp():
    import pyarrow.parquet as pq
    out = []
    for t, (name, n) in ACP.items():
        rows = sorted(pq.read_table(os.path.join(HERE, "cache", "acpbench", f"acp_{t}_mcq_test.parquet")).to_pylist(), key=lambda r: r["id"])
        for r in sorted(random.Random(f"{SEED}-ACPBench-{t}").sample(rows, n), key=lambda r: r["id"]):
            out.append({"id": f"tf-acpbench-{t}-{r['id']}", "part": "C", "source": "ACPBench", "stratum": name, "prompt": MC_PROMPT.format(q=(r["context"].strip() + "\n" + r["question"].strip())),
                        "answer": r["answer"].strip().upper(), "grader": "mcq_boxed", "meta": {"task": name, "group": r["group"]}, "k": 1, "max_tokens": MAXTOK, "seed": SEED, "version": VERSION})
    return out

def alloc(sizes, total):
    """largest remainder, ties by key order"""
    tot = sum(sizes.values()); q = {k: total * v / tot for k, v in sizes.items()}; a = {k: int(v) for k, v in q.items()}
    for k in sorted(q, key=lambda k: (-(q[k] - a[k]), k))[: total - sum(a.values())]: a[k] += 1
    return a

def build_math_extra():
    A = [json.loads(l) for l in open(os.path.join(HERE, "items_A.jsonl"))]; used = {i["id"] for i in A if i["source"] == "MATH-500"}
    pool = [x for x in g3.pools()["MATH-500"] if f"tf-math500-{x['key']}" not in used]
    by = {l: sorted([x for x in pool if x["meta"]["level"] == l], key=lambda x: x["key"]) for l in range(1, 6)}
    a = alloc({l: len(v) for l, v in by.items()}, MATH_EXTRA); out = []
    for l, n in a.items():
        for x in sorted(random.Random(f"{SEED}-MATH-500-extra-L{l}").sample(by[l], n), key=lambda x: x["key"]):
            out.append({"id": f"tf-math500-{x['key']}", "part": "C", "source": "MATH-500", "stratum": f"L{l}", "prompt": MATH_PROMPT.format(q=x["q"]), "answer": x["a"], "grader": "math_equiv",
                        "meta": x["meta"], "k": 1, "max_tokens": MAXTOK, "seed": SEED, "version": VERSION})
    return out, a, {l: len(v) for l, v in by.items()}

def main():
    items = build_rg() + build_spatial() + build_acp(); extra, mal, remaining = build_math_extra(); items += extra
    assert len({i["id"] for i in items}) == len(items) == 550, len(items)
    seen = {}
    for p in ("items_A.jsonl", "items_B.jsonl"):
        for l in open(os.path.join(HERE, p)): seen[json.loads(l)["prompt"]] = p
    prompts = [i["prompt"] for i in items]; assert len(set(prompts)) == len(prompts), "duplicate prompt inside C"; assert not [p for p in prompts if p in seen], "prompt shared with A/B"
    with open(os.path.join(HERE, "items_C.jsonl"), "w") as f:
        for i in items: f.write(json.dumps(i) + "\n")
    ids = {s: [i["id"] for i in items if i["source"] == s] for s in dict.fromkeys(i["source"] for i in items)}
    json.dump({"version": VERSION, "part": "C", "seed": SEED, "n": len(items), "note": "ids only for the public repo; plaintext items_C.jsonl is local-only (SpatialEval has no declared licence; MATH parent set)", "ids": ids}, open(os.path.join(HERE, "ids_C.json"), "w"), indent=1)
    A = [json.loads(l) for l in open(os.path.join(HERE, "items_A.jsonl"))]; gs = sorted(i["id"] for i in A if i["source"] == "GSM8K")
    drop = sorted(random.Random(f"{SEED}-GSM8K-drop25").sample(gs, 25))
    json.dump({"set": "crater-eval-1275", "seed": SEED, "how": "items_A.jsonl and items_B.jsonl are NOT edited. The 1,275 set = items_A minus drop_ids + items_B + items_C.",
               "drop_ids": {"GSM8K": drop}, "gsm8k_kept": 125, "math500": {"in_A": 200, "added_in_C": len(extra), "total": 250, "extra_by_level": mal, "remaining_pool_by_level": remaining,
               "note": "level 1 has 43 items in MATH-500, 40 used in A: 50-per-level is impossible; extra drawn proportional to the remaining pool (largest remainder)"}}, open(os.path.join(HERE, "adjust_1275.json"), "w"), indent=1)
    p = {"spatialeval": os.path.join("cache", "spatialeval", "tqa_test.parquet"), "acpbench_app": os.path.join("cache", "acpbench", "acp_app_mcq_test.parquet"), "acpbench_prog": os.path.join("cache", "acpbench", "acp_prog_mcq_test.parquet")}
    json.dump({"seed": SEED, "sources": {
        "Reasoning-Gym": {"package": "reasoning-gym", "version": RG_VERSION, "repo": "github.com/open-thought/reasoning-gym", "licence": "Apache-2.0 (repository README; PyPI metadata)", "tasks": {t: {"items": n, "config": c} for t, n, c in TASKS}, "note": "procedural; regenerated from seed 20261206+task index, ids and questions checked by test"},
        "SpatialEval-text": {"repo": "MilaWang/SpatialEval", "commit": "59ce0450bf65ae8dfa3590062442cf642474d7fe", "file": "tqa/test-00000-of-00001.parquet", "licence": "NONE declared on card or code repo -> ids only, never public plaintext", "sha256": sha(os.path.join(HERE, p["spatialeval"])), "local": p["spatialeval"], "items_total": 4635},
        "ACPBench": {"repo": "ibm-research/acp_bench", "commit": "05e5883d9afbcfa3bdc8f270cb345ef0b9526d4a", "files": {"acp_app_mcq/test.parquet": sha(os.path.join(HERE, p["acpbench_app"])), "acp_prog_mcq/test.parquet": sha(os.path.join(HERE, p["acpbench_prog"]))}, "local": [p["acpbench_app"], p["acpbench_prog"]], "licence": "cdla-permissive-2.0 (dataset card)"}}},
        open(os.path.join(HERE, "sources_C.json"), "w"), indent=1)
    from collections import Counter
    print(Counter(i["source"] for i in items), Counter(i["stratum"] for i in items if i["source"] == "Reasoning-Gym"), mal)
if __name__ == "__main__": main()
