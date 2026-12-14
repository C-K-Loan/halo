#!/usr/bin/env python3
"""T2c prep: ask the TEACHER (Mistral Small 4, reasoning off) to CONDENSE the prose of each stored SFT reply; the final answer block is NEVER written by the model.

Per row: user prompt (kept byte-identical) + assistant reply = PROSE + "\\n\\n"? + TAIL, where TAIL = original text from the LAST \\boxed{ to the end of the reply.
The model rewrites only PROSE (reply minus TAIL) into AT MOST 3 SENTENCES (<= ~80 tokens, hard validator: <= --max-sent sentences and <= --max-chars chars, default 3 / 420). Code re-appends the ORIGINAL TAIL, then asserts with the same parser the env uses
(crater15.parse.boxed_contents): last box content identical, exactly one box, tail byte-identical. Further guards (each failure = retry, max 2 retries):
  no "\\boxed" in the model prose; sentences <= --max-sent and chars <= --max-chars (and >= 40 chars); every number in the new prose occurs in the original reply or the game prompt (no invented facts).
After 3 failed tries: --on-fail keep (default: original row, meta.condensed=false) or drop. Report the share.
DRY-RUN is the DEFAULT: prints the exact request for 2 rows, token counts, cost estimate and suggested cap; sends NOTHING. A real run needs --yes-api --max-usd X
(key via `your secret manager (key: shared/mistral_key)`, read at run time, never printed). Calls are cached in <out>.calls.jsonl (rerun = no repeat spend). Concurrency 8.
  python3 tools/condense_traces.py [--in F] [--out F] [--limit N] [--target 0.33] [--no-context] [--yes-api --max-usd 4]
Then: results/ministral3_base/.venv/bin/python tools/check_sft_eos.py --data <out>   (EOS / mask / length check of the SFT code path)."""
import sys, os, json, re, argparse, hashlib, threading, time, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, CRATER)
from crater15.parse import boxed_contents
URL, HOST = "https://api.mistral.ai/v1/chat/completions", "api.mistral.ai"
MODEL, PM_IN, PM_OUT = "mistral-small-2603", 0.15, 0.60        # same as crater15/selfplay.py (USD per million tokens)
CHARS_PER_TOK = 2.6; CHARS_PER_TOK_WORST = 2.3
DEF_IN = os.path.join(CRATER, "results/crater15_dataset/sft_n1_273.jsonl")
DEF_OUT = os.path.join(CRATER, "results/crater15_dataset/sft_n1_273_condensed.jsonl")
TEMP, MAX_TOKENS, TRIES = 0.2, 200, 3
MAXSENT, MAXCHARS = 3, 420          # ~80 tokens of prose (measured ~2.6 chars/token)

SYSTEM = ("You are an editor. You get the text of a turn-based artillery game (rules + observation) and a player's written reasoning for its move. "
          "Compress the reasoning into AT MOST 3 SHORT SENTENCES (about 60 words in total), first person, plain text, no lists, no headers, no line breaks. "
          "Sentence 1: the key geometry/rule fact that drives the move (distance, wind effect, height difference, mine/crate, ammo). Sentences 2-3: why this walk/jump and this angle, power (and fuse) were chosen. "
          "Use only facts and numbers already present in the original reasoning. Do not change or add any decision. "
          "Do NOT write the final answer and do not write \\boxed; the final answer is appended by someone else. Output only the 1-3 sentences.")


def split_reply(t):
    i = t.rfind("\\boxed{")
    return (t[:i].rstrip(), t[i:]) if i >= 0 else (t, "")


def nums(s): return set(re.findall(r"-?\d+", s))


def build_user(game, prose, target=None, context=True):
    ctx = f"GAME TEXT (for reference only, do not copy it):\n{game}\n\n" if context else ""
    return f"{ctx}ORIGINAL REASONING:\n{prose}\n\nCompress it into at most 3 short sentences (about 60 words). Output only those sentences."


def n_sent(p): return len([x for x in re.split(r"(?<=[.!?])\s+", p.strip()) if x.strip()])


def accept(prose_new, row, prose, tail, max_sent=MAXSENT, max_chars=MAXCHARS):
    """-> (ok, reason, full_reply). Pure function (tested)."""
    p = prose_new.strip()
    if not p: return False, "empty", None
    if "\\boxed" in p or "boxed{" in p: return False, "model wrote a box", None
    if "\n" in p or len(p) > max_chars or len(p) < 40 or n_sent(p) > max_sent: return False, f"too long/short ({len(p)} chars, {n_sent(p)} sent)", None
    if not nums(p) <= (nums(prose) | nums(row["messages"][0]["content"])): return False, "invented numbers", None
    full = p + "\n\n" + tail
    orig = row["messages"][1]["content"]
    bo, bn = boxed_contents(orig), boxed_contents(full)
    if len(bn) != 1 or bn[-1] != bo[-1]: return False, "answer changed", None
    if full[full.rfind("\\boxed{"):] != tail: return False, "tail differs", None
    return True, "ok", full


class HardCap(SystemExit): pass


class RealClient:
    def __init__(self, keyval): self.k = keyval
    def complete(self, system, user, max_tokens):
        import urllib.request, urllib.error
        b = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "max_tokens": max_tokens, "temperature": TEMP, "reasoning_effort": "none"}
        data = json.dumps(b).encode(); err = None
        for a in range(2):
            r = urllib.request.Request(URL, data, {"Content-Type": "application/json", "Accept": "application/json", "Authorization": "Bearer " + self.k})
            assert r.host == HOST
            try:
                with urllib.request.urlopen(r, timeout=300) as resp: js = json.load(resp)
            except urllib.error.HTTPError as e:
                err = f"http {e.code}"
                if e.code in (429, 500, 502, 503, 504) and a == 0: time.sleep(5); continue
                break
            except (TimeoutError, ConnectionError, urllib.error.URLError) as e:
                err = repr(e)[:100]
                if a == 0: time.sleep(5); continue
                break
            ch = js["choices"][0]; u = js.get("usage") or {}; c = ch["message"].get("content") or ""
            if isinstance(c, list): c = "".join(x.get("text", "") for x in c if x.get("type") == "text")
            return {"text": c, "finish": ch.get("finish_reason"), "tin": u.get("prompt_tokens", 0), "tout": u.get("completion_tokens", 0)}
        return {"failed": err}


def est_tokens(s, worst=False): return len(s) / (CHARS_PER_TOK_WORST if worst else CHARS_PER_TOK)


def estimate(rows, target, context, retry_rate=0.25):
    tin = tout = 0.0
    for r in rows:
        prose, _ = split_reply(r["messages"][1]["content"])
        u = build_user(r["messages"][0]["content"], prose, target, context)
        tin += est_tokens(SYSTEM + u); tout += min(est_tokens(prose), 80)*0+75
    base = (tin * PM_IN + tout * PM_OUT) / 1e6
    worst = sum((est_tokens(SYSTEM + build_user(r["messages"][0]["content"], split_reply(r["messages"][1]["content"])[0], target, context), True) * PM_IN + MAX_TOKENS * PM_OUT) / 1e6 for r in rows) * TRIES
    return {"rows": len(rows), "in_tokens": int(tin), "out_tokens": int(tout), "expected_usd_one_pass": round(base, 3), "expected_usd_with_retries": round(base * (1 + retry_rate * 1.3), 3),
            "worst_usd_all_rows_3_tries_at_max_tokens": round(worst, 2)}


def process(row, client, a, spend, lock, cache, log):
    prose, tail = split_reply(row["messages"][1]["content"]); game = row["messages"][0]["content"]; rid = row["meta"]["row_id"]
    if not tail: return row, "no_box"
    user = build_user(game, prose, a.target, not a.no_context); last = "none"
    for t in range(TRIES):
        key = f"{rid}#{t}"
        if key in cache: rec = cache[key]
        else:
            w = (est_tokens(SYSTEM + user, True) * PM_IN + MAX_TOKENS * PM_OUT) / 1e6
            with lock:
                if spend[0] + w > a.max_usd: raise HardCap(f"max-usd {a.max_usd} would be exceeded (spent {spend[0]:.4f}); stop")
                spend[0] += w                                                    # reserve worst case, refund below
            rec = client.complete(SYSTEM, user if t == 0 else user + "\n\nYour previous attempt was rejected (" + last + "). Follow the 3-sentence limit and no-new-facts rules exactly.", MAX_TOKENS)
            real = 0 if rec.get("failed") else (rec["tin"] * PM_IN + rec["tout"] * PM_OUT) / 1e6
            with lock:
                spend[0] += real - w
                with open(log, "a") as f: f.write(json.dumps({"key": key, **rec, "usd": real}) + "\n")
        if rec.get("failed"): last = "call failed"; continue
        if rec.get("finish") == "length": last = "cut off"; continue
        ok, why, full = accept(rec["text"], row, prose, tail, a.max_sent, a.max_chars)
        if ok:
            out = {"messages": [row["messages"][0], {"role": "assistant", "content": full}], "meta": {**row["meta"], "condensed": True, "chars_orig": len(row["messages"][1]["content"]), "chars_new": len(full)}}
            return out, "ok" if t == 0 else f"ok_retry{t}"
        last = why
    return row, "fail:" + last


def sha(p):
    h = hashlib.sha256(); h.update(open(p, "rb").read()); return h.hexdigest()


def run(a, client=None):
    rows = [json.loads(l) for l in open(a.inp)]
    if a.limit: rows = rows[:a.limit]
    if a.move_only:
        out = [{"messages": [r["messages"][0], {"role": "assistant", "content": split_reply(r["messages"][1]["content"])[1]}], "meta": {**r["meta"], "condensed": "move_only"}} for r in rows]
        assert all(boxed_contents(o["messages"][1]["content"]) == boxed_contents(r["messages"][1]["content"])[-1:] for o, r in zip(out, rows))
        with open(a.out, "w") as f:
            for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("move-only written", a.out, len(out), "sha256", sha(a.out)); return {"rows": len(out)}
    est = estimate(rows, a.target, not a.no_context)
    sug = round(est["expected_usd_with_retries"] * 2, 1)
    if not a.yes_api:
        print("DRY RUN (nothing sent). model", MODEL, "reasoning_effort none, temp", TEMP, "max_tokens", MAX_TOKENS, "concurrency", a.workers)
        for r in rows[:2]:
            prose, tail = split_reply(r["messages"][1]["content"])
            print("---- system ----\n" + SYSTEM + "\n---- user (" + str(len(build_user(r["messages"][0]["content"], prose, a.target, not a.no_context))) + " chars; game text elided in print) ----\n" +
                  build_user("<game text elided>", prose, a.target, not a.no_context)[:900] + " ...\n---- tail kept byte-identical ----\n" + tail)
        print(json.dumps(est, indent=1)); print(f"suggested --max-usd {sug} (about 2x expected incl. retries); hard worst case is above and is only a bound, the cap stops the run earlier")
        return est
    if not a.max_usd: raise SystemExit("--yes-api needs --max-usd")
    if client is None:
        import subprocess
        client = RealClient(subprocess.run(["secret-tool", "get", "shared/mistral_key"], capture_output=True, text=True, check=True).stdout.strip())
    log = a.out + ".calls.jsonl"; cache = {}
    if os.path.exists(log):
        for l in open(log):
            d = json.loads(l); cache[d["key"]] = d
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock(); spend = [0.0]; res = [None] * len(rows); stat = collections.Counter(); stopped = None
    def job(i):
        res[i] = process(rows[i], client, a, spend, lock, cache, log)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, i) for i in range(len(rows))]
        for f in futs:
            try: f.result()
            except HardCap as e: stopped = str(e)
    if stopped: print("STOPPED:", stopped, "-> no output written (rerun with a higher cap; cached calls are free)"); return None
    out_rows = []
    for r, s in res:
        stat[s.split(":")[0] if s.startswith("fail") else s] += 1
        if s.startswith("fail"):
            if a.on_fail == "drop": continue
            r = {**r, "meta": {**r["meta"], "condensed": False}}
        out_rows.append(r)
    with open(a.out, "w") as f:
        for r in out_rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    co = [r for r in out_rows if r["meta"].get("condensed")]
    man = {"source": os.path.relpath(a.inp, CRATER), "source_sha256": sha(a.inp), "output": os.path.relpath(a.out, CRATER), "output_sha256": sha(a.out), "rows_in": len(rows), "rows_out": len(out_rows),
           "status": dict(stat), "fail_share": round(sum(v for k, v in stat.items() if k == "fail") / len(rows), 4), "on_fail": a.on_fail, "model": MODEL, "temperature": TEMP, "max_sent": a.max_sent, "max_chars": a.max_chars,
           "context": not a.no_context, "chars_ratio_condensed_rows": round(sum(r["meta"]["chars_new"] for r in co) / max(1, sum(r["meta"]["chars_orig"] for r in co)), 3), "spent_usd_est": round(spend[0], 4)}
    json.dump(man, open(a.out.replace(".jsonl", ".manifest.json"), "w"), indent=1); print(json.dumps(man, indent=1)); return man


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=DEF_IN); ap.add_argument("--out", default=DEF_OUT); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target", type=float, default=0); ap.add_argument("--max-sent", type=int, default=MAXSENT); ap.add_argument("--max-chars", type=int, default=MAXCHARS)
    ap.add_argument("--move-only", action="store_true", help="FREE, no API: reply = the answer block only (arm T2d)")
    ap.add_argument("--no-context", action="store_true", help="do not send the game text (cheaper, but the model cannot check facts)")
    ap.add_argument("--on-fail", choices=["keep", "drop"], default="keep"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--yes-api", action="store_true"); ap.add_argument("--max-usd", type=float, default=0)
    run(ap.parse_args(argv))


if __name__ == "__main__": main()
