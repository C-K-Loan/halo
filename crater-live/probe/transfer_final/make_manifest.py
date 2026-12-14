"""Writes manifest_1275.json: counts per dataset and tier, expected generations, sha256 per item file, licence note per source.   python3 -I make_manifest.py   (stdlib only; run after build_C.py)"""
import hashlib, json, os
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
TIER = {"MATH-500": "Maths", "GSM8K": "Maths", "AMC23": "Maths", "AIME24": "Maths", "MMLU-Pro": "General", "PHYSICS-en": "Physics", "JEEBench-physics": "Physics", "OlympiadBench-physics": "Physics", "IPhO": "Physics",
        "Reasoning-Gym": "Near transfer", "SpatialEval-text": "Near transfer", "ACPBench": "Near transfer"}
CARD = {"MATH-500": 250, "GSM8K": 125, "PHYSICS-en": 128, "Reasoning-Gym": 250, "SpatialEval-text": 125, "ACPBench": 125, "AMC23": 40, "AIME24": 30, "MMLU-Pro": 80, "JEEBench-physics": 50, "OlympiadBench-physics": 41, "IPhO": 31}
LICENCE = {"MATH-500": "MIT (MATH; HuggingFaceH4/MATH-500 card has none)", "GSM8K": "MIT", "AMC23": "none declared (AoPS problems)", "AIME24": "none declared (AoPS problems)", "MMLU-Pro": "MIT (TIGER-Lab card)",
           "PHYSICS-en": "MIT (desimfj/PHYSICS card)", "JEEBench-physics": "MIT card; exam questions (c) JEE organisers: ids only", "OlympiadBench-physics": "Apache-2.0 (card)", "IPhO": "none declared; (c) IPhO organisers: ids only",
           "Reasoning-Gym": "Apache-2.0 (reasoning-gym 0.1.25, procedural: items are regenerable from seed)", "SpatialEval-text": "NONE declared on card or code repo: ids only, never public plaintext", "ACPBench": "CDLA-Permissive-2.0 (dataset card)"}
def load(p): return [json.loads(l) for l in open(os.path.join(HERE, p)) if l.strip()]
def final_items():
    drop = set(json.load(open(os.path.join(HERE, "adjust_1275.json")))["drop_ids"]["GSM8K"])
    return [i for i in load("items_A.jsonl") if i["id"] not in drop] + load("items_B.jsonl") + load("items_C.jsonl")
def main():
    items = final_items(); assert len({i["id"] for i in items}) == len(items)
    by = {}
    for i in items:
        d = by.setdefault(i["source"], {"tier": TIER[i["source"]], "items": 0, "k": i["k"], "generations": 0, "files": Counter()}); d["items"] += 1; d["generations"] += i["k"]; d["files"][i["part"]] += 1
    tiers = {}
    for s, d in by.items():
        t = tiers.setdefault(d["tier"], {"items": 0, "generations": 0}); t["items"] += d["items"]; t["generations"] += d["generations"]; d["files"] = dict(d["files"]); d["card_29_items"] = CARD[s]; d["matches_card"] = CARD[s] == d["items"]; d["licence"] = LICENCE[s]
    files = {p: {"sha256": hashlib.sha256(open(os.path.join(HERE, p), "rb").read()).hexdigest(), "items": len(load(p)) if p.endswith(".jsonl") else None} for p in ("items_A.jsonl", "items_B.jsonl", "items_C.jsonl", "adjust_1275.json", "ids_C.json", "sources_C.json")}
    out = {"set": "crater-eval-1275", "seed": "20261206", "construction": "items_A.jsonl minus adjust_1275.json drop_ids.GSM8K (25) + items_B.jsonl + items_C.jsonl; A and B are unedited", "total_items": len(items), "total_generations": sum(i["k"] for i in items),
           "card_29": {"items": 1275, "generations": 1765}, "per_dataset": by, "per_tier": tiers, "built_subset_750": {"files": ["items_A.jsonl", "items_B.jsonl"], "items": 750, "generations": sum(i["k"] for p in ("items_A.jsonl", "items_B.jsonl") for i in load(p))},
           "files": files, "private": "items_*.jsonl and cache/ are local only (PRIVATE_FILES); IPhO, JEEBench, SpatialEval ship as ids only"}
    json.dump(out, open(os.path.join(HERE, "manifest_1275.json"), "w"), indent=1); print(out["total_items"], out["total_generations"], {k: v for k, v in tiers.items()})
if __name__ == "__main__": main()
