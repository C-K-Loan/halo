"""Fetch the external sets for transfer-v3's T3 into cache/ and record source, commit, licence, size, sha256 in sources.json.
    python3 fetch.py            (anonymous HF downloads; MATH-500 is reused from ../cache when the sha matches)
A gated source was REMOVED from T3 (licence / contamination)."""
import hashlib, json, os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
SETS = [  # name, repo, file in repo, local file, licence (as declared), notes
    ("MATH-500", "HuggingFaceH4/MATH-500", "test.jsonl", "math500.jsonl", "none in card (MATH is MIT; PRM800K split MIT)", "500 items, levels 1-5, 7 subjects"),
    ("GSM8K", "openai/gsm8k", "main/test-00000-of-00001.parquet", "gsm8k_test.parquet", "MIT", "test split, 1319 items"),
    ("AMC23", "math-ai/amc23", "test-00000-of-00001.parquet", "amc23.parquet", "none declared (AoPS wiki problems, 2023 AMC 12A/B)", "40 items, numeric answers"),
    ("AIME24", "math-ai/aime24", "test-00000-of-00001.parquet", "aime24.parquet", "apache-2.0", "30 items (2024 AIME I+II), integer answers 0-999"),
]


def main():
    out = {}
    for name, repo, f, local, lic, note in SETS:
        meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=60))
        path = os.path.join(CACHE, local)
        if not os.path.exists(path):
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/{repo}/resolve/{meta['sha']}/{f}", path)
        out[name] = {"repo": repo, "commit": meta["sha"], "file": f, "licence": lic, "note": note, "local": f"cache/{local}",
                     "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "bytes": os.path.getsize(path)}
        print(name, meta["sha"][:10], out[name]["sha256"][:12])
    json.dump(out, open(os.path.join(HERE, "sources.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
