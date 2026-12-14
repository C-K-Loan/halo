"""Run probe 'transfer-v3' on one or several checkpoints against an OpenAI-compatible server (SGLang/vLLM), CPU-side client.

    python3 run_transfer.py --url http://localhost:30000 --mode quick --models q06-base:lora1 ... --out-prefix s1-
    python3 run_transfer.py --url ... --mode full  --models <final checkpoint>
Speed rules: k by tier (T1/T2/T3 4, T4 1), a token cap per tier, ONE burst per checkpoint (every item of the checkpoint
submitted together), checkpoints probed back to back on ONE server.  QUICK = T1 only; FULL = all four tiers.
Each result records wall seconds, prompt/completion tokens and the truncation rate per tier.  Output: results/<name>.json.
Needs the GPU server: do not launch it from here without a card in research/review-queue.md."""
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import scorer

MODES = {"quick": ("T1",), "full": ("T1", "T2", "T3", "T4"), "t3": ("T3",)}
OUT = os.path.join(HERE, "results")


def load_items(mode="full", path=None):
    tiers = MODES[mode]
    return [i for i in (json.loads(l) for l in open(path or os.path.join(HERE, "items.jsonl")) if l.strip()) if i["tier"] in tiers]


def request(url, model, item, temp, seed, check=None):
    if check:
        check(url, model)
    body = {"model": model, "messages": [{"role": "user", "content": item["prompt"]}], "n": item["k"], "temperature": temp,
            "top_p": 0.95, "max_tokens": item["max_tokens"], "chat_template_kwargs": {"enable_thinking": False}}
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    ch = d["choices"]
    u = d.get("usage") or {}
    return ([c["message"]["content"] or "" for c in ch], [c.get("finish_reason") == "length" for c in ch],
            u.get("prompt_tokens", 0), u.get("completion_tokens", 0))


def probe_checkpoint(url, model, mode="full", temp=0.7, seed=20261203, check=None, items=None):
    """ONE burst: every item (all tiers of the mode) submitted at once. Returns the result dict."""
    import zlib
    items = items or load_items(mode)
    t0 = time.time()
    with ThreadPoolExecutor(min(len(items), 256)) as ex:
        outs = list(ex.map(lambda it: request(url, model, it, temp, (seed + zlib.crc32(it["id"].encode())) % 2**31, check), items))
    wall = time.time() - t0
    rows, tok = [], {}
    for it, (replies, cut, pt, ct) in zip(items, outs):
        scores = [scorer.score_item(it, r) for r in replies]
        rows.append({"id": it["id"], "tier": it["tier"], "pair_id": it.get("pair_id"), "system": it.get("system"),
                     "k": len(scores), "scores": scores, "pass": sum(scores) / len(scores)})
        t = tok.setdefault(it["tier"], {"prompt_tokens": 0, "completion_tokens": 0, "generations": 0, "truncated": 0})
        t["prompt_tokens"] += pt; t["completion_tokens"] += ct; t["generations"] += len(replies); t["truncated"] += sum(cut)
    for t in tok.values():
        t["truncation_rate"] = round(t["truncated"] / t["generations"], 3)
    return {"probe_version": scorer.VERSION, "model": model, "mode": mode, "temp": temp, "seed": seed, "wall_seconds": round(wall, 1),
            "generations": sum(t["generations"] for t in tok.values()),
            "prompt_tokens": sum(t["prompt_tokens"] for t in tok.values()),
            "completion_tokens": sum(t["completion_tokens"] for t in tok.values()), "tokens_by_tier": tok,
            "rows": rows, "summary": scorer.summarize(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="served model names, probed back to back on one server")
    ap.add_argument("--mode", choices=sorted(MODES), default="quick")
    ap.add_argument("--out-prefix", default="")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--items", default=None, help="alternative items file (e.g. items_0.6b.jsonl from gate.py)")
    a = ap.parse_args()
    import run_probe as rp                                   # keep its adapter-name guard (bare LoRA name = silently the base)
    os.makedirs(OUT, exist_ok=True)
    for m in a.models:
        res = probe_checkpoint(a.url, f"{rp.LORA_BASE[m]}:{m}" if m in rp.LORA_BASE else m, a.mode, a.temp, check=rp._check_model_name, items=load_items(a.mode, a.items))
        path = os.path.join(OUT, f"{a.out_prefix}{m.replace('/', '_').replace(':', '_')}-{a.mode}.json")
        json.dump(res, open(path, "w"))
        print(m, a.mode, f"{res['wall_seconds']}s", res["completion_tokens"], "completion tokens", json.dumps(res["summary"]), flush=True)


if __name__ == "__main__":
    main()
