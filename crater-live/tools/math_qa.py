#!/usr/bin/env python3
""" math_qa: can the models do the arithmetic the aiming method needs? 40 generated items with exact keys (seed 360), 2% relative tolerance (chain items: power +-2 absolute).
Types: mul (8 decimal multiply/divide), sqrt (6, one decimal), trig (6, tan AND cos of 35/45/55/65, graded per value), chain_given (10, full 6-step aim chain, tan/cos given), chain_nogiven (10, same, not given).
Prompt for every item: 'Reason step by step, put the final answer in \\boxed{}.' + question; max_tokens 2000 the 600 run is kept as *_600 files).
  gen:      python3 tools/math_qa.py gen                       -> results/aim_probe/math_qa_items.json
  teacher:  python3 tools/math_qa.py run --label teacher --model mistral-small-2603 --base-url https://api.mistral.ai/v1 --price-in 0.15 --price-out 0.60 --max-usd 0.50 --extra-body '{"reasoning_effort":"none"}'
  student:  python3 tools/math_qa.py run --label t2_25 --model crater-model --base-url http://127.0.0.1:8010/v1 --free        (vLLM server up; see tools/math_qa_student.py)
  proxy:    ... --label proxy_ministral3b_hosted --model ministral-3b-latest (PROXY of the student, NOT the student)
  report:   python3 tools/math_qa.py report [--labels a,b]     -> ONE table (stdout; also results/aim_probe/math_qa_report.md)
  dry-run:  python3 tools/math_qa.py --dry-run                 (FAKE local OpenAI-compatible server, canned answers; no network, no key, no spend)
Key: env MISTRAL_API_KEY else `your secret manager (key: shared/mistral_key)`, in-process only, never printed."""
import argparse, json, math, os, random, re, subprocess, sys, threading, http.server, tempfile, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "game_score")); sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "aim_probe"); ITEMS = os.path.join(OUT, "math_qa_items.json")
PRE = "Reason step by step, put the final answer in \\boxed{}.\n\n"; MAXTOK = int(os.environ.get("MATHQA_MAXTOK", "600")); SEED = 360; ANGLES = [35, 45, 55, 65]
METHOD = """HOW TO AIM (do this arithmetic step by step):
1. dx = enemy x - your x.   dy = (enemy ground + 1) - (your ground + 1.5).
2. a = 0.3 x wind.
3. Use the given angle. T = tan(angle), C = cos(angle).
4. t2 = (dx x T - dy) / (5 + 0.5 x a x T).   t = sqrt(t2).
5. speed = (dx - 0.5 x a x t2) / (C x t).   power = speed / 0.4, rounded."""
TYPES = ["mul", "sqrt", "trig", "chain_given", "chain_nogiven"]


def chain_key(dx, dy, wind, ang):
    a = 0.3 * wind; T = math.tan(math.radians(ang)); C = math.cos(math.radians(ang)); t2 = (dx * T - dy) / (5 + 0.5 * a * T)
    if t2 <= 0: return None
    t = math.sqrt(t2); sp = (dx - 0.5 * a * t2) / (C * t); return dict(a=a, T=T, C=C, t2=t2, t=t, speed=sp, power=sp / 0.4)


def gen():
    r = random.Random(SEED); items = []
    for i in range(8):
        while True:
            if i % 2 == 0: x, y = r.randint(12, 99), round(r.uniform(1.05, 9.99), 3); q = f"{x} * {y}"; k = x * y
            else: y = round(r.uniform(1.5, 9.99), 2); k = round(r.uniform(20, 300), 1); x = round(k * y, 1); q = f"{x} / {y}"; k = x / y
            break
        items.append(dict(id=f"mul{i}", type="mul", question=f"Compute {q}. Give the result to 3 significant digits.", key=[k], tol=0.02, meta={}))
    for i in range(6):
        n = r.randint(5, 60); items.append(dict(id=f"sqrt{i}", type="sqrt", question=f"Compute the square root of {n}. Give the answer to one decimal place.", key=[math.sqrt(n)], tol=0.02, meta={"n": n}))
    for i in range(6):
        ang = ANGLES[i % 4] if i < 4 else r.choice(ANGLES); items.append(dict(id=f"trig{i}", type="trig", question=f"For an angle of {ang} degrees, compute tan and cos. Give both to two decimals, in the order tan, cos, separated by a space, inside the box (for example \\boxed{{1.23 0.45}}).",
                                                                         key=[math.tan(math.radians(ang)), math.cos(math.radians(ang))], tol=0.02, meta={"angle": ang}))
    for kind, given in (("chain_given", True), ("chain_nogiven", False)):
        for i in range(10):
            while True:
                dx, wind, ang = r.randint(30, 90), r.randint(-12, 12), ANGLES[(i + (0 if given else 2)) % 4] if i < 8 else r.choice(ANGLES); dyi = r.randint(-10, 15); dy = dyi - 0.5
                ck = chain_key(dx, dy, wind, ang)
                if ck and 10 <= ck["power"] <= 100: break
            ox = r.randint(5, 20); og = r.randint(10, 40); eg = og + dyi; ex = ox + dx
            q = (f"Artillery aiming problem. Your worm stands at x={ox}, ground={og}. The enemy is to your RIGHT at x={ex}, ground={eg}. Wind is {wind} (positive blows right). You fire a bazooka at angle {ang} degrees.\n"
                 f"Physics: the shell starts 1.5 above your ground, launch speed = 0.4 x power, gravity 10, wind adds sideways acceleration 0.3 x wind.\n\n{METHOD}\n")
            q += (f"Given: tan({ang}) = {ck['T']:.3f}, cos({ang}) = {ck['C']:.3f}.\n" if given else "")
            q += "What power (rounded to a whole number) hits the enemy? Put only the power number in the box."
            items.append(dict(id=f"{kind}{i}", type=kind, question=q, key=[ck["power"]], tol=2.0, meta=dict(dx=dx, dy=dy, wind=wind, angle=ang, **{k: round(v, 6) for k, v in ck.items()})))
    for it in items: it["prompt"] = PRE + it["question"]
    json.dump(dict(seed=SEED, items=items), open(ITEMS, "w"), indent=1); print("wrote", ITEMS, len(items), "items"); return items


# ---- grading ----
NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*|[-+]?\.\d+")
def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0: return None
    j, d = i + 7, 1; s = j
    while j < len(text) and d:
        d += (text[j] == "{") - (text[j] == "}"); j += 1
    return text[s:j - 1] if d == 0 else None          # unclosed = cut off
def nums(s): return [float(x.replace(",", "")) for x in NUM.findall(s or "") if x.replace(",", "").strip("+-.") != ""]
def grade(it, text, finish=""):
    b = last_boxed(text or ""); n = nums(b) if b is not None else []; k = it["key"]
    if b is None or len(n) < len(k): return dict(ok=[False] * len(k), got=n, err="no_boxed_or_cut_off" if (b is None or finish == "length") else "wrong_format_missing_numbers", boxed=b)
    n = n[:len(k)]; ok = [abs(g - x) <= (it["tol"] if it["type"].startswith("chain") else it["tol"] * abs(x)) for g, x in zip(n, k)]
    return dict(ok=ok, got=n, err=None if all(ok) else classify(it, n, text), boxed=b)
def classify(it, got, text):
    t, m, g = it["type"], it["meta"], got[0]; tn = nums(text)
    if t == "mul": return "arith_slip_multiply_divide"
    if t == "sqrt": return "sqrt_error"
    if t == "trig": return "wrong_tan_cos_value"
    P = m["power"]; a, T, C, t2, tt = m["a"], m["T"], m["C"], m["t2"], m["t"]
    if abs(g - m["speed"]) <= 2: return "unit_rounding_speed_not_power"
    if abs(g - P) <= 5: return "unit_rounding"
    if abs(g - (m["dx"] - 0.5 * a * t2) / (C * t2) / 0.4) <= 2: return "sqrt_error_t2_for_t"
    alt = chain_key(m["dx"], m["dy"], -m["wind"], m["angle"]); alt2 = chain_key(m["dx"], -m["dy"], m["wind"], m["angle"])
    if (alt and abs(g - alt["power"]) <= 2) or (alt2 and abs(g - alt2["power"]) <= 2): return "wrong_formula_sign_order"
    if it["type"] == "chain_nogiven" and not any(abs(x - T) <= 0.02 * T for x in tn) or it["type"] == "chain_nogiven" and not any(abs(x - C) <= 0.02 * C for x in tn): return "wrong_tan_cos_value"
    return "arith_slip_chain_other"


# ---- run ----
def get_key(env="MISTRAL_API_KEY"):
    if os.environ.get(env): return
    r = subprocess.run(["secret-tool", "get", "shared/mistral_key"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip(): raise SystemExit("no key: set MISTRAL_API_KEY or make `your secret manager (key: shared/mistral_key)` work (value never printed)")
    os.environ[env] = r.stdout.strip()

def run(a):
    global MAXTOK; MAXTOK = a.max_tokens
    from opponent_openai_compat import OpenAICompat
    items = json.load(open(ITEMS))["items"]; os.makedirs(a.out, exist_ok=True); key_env = a.key_env
    if not a.free and not a.no_key_fetch: get_key(key_env)
    if a.free: os.environ.setdefault(key_env, "free-local-no-key")
    ad = OpenAICompat(a.base_url, a.model, key_env, a.price_in, a.price_out, a.max_usd, a.temperature, MAXTOK, 120.0, 1, a.backoff, os.path.join(a.out, f"{a.label}.cost.jsonl"), a.concurrency, os.path.join(a.out, f"{a.label}.STOP"), "max_tokens", json.loads(a.extra_body))
    from concurrent.futures import ThreadPoolExecutor
    class G: pass
    def one(it):
        g = G(); g.seed = it["id"]; rep = ad.reply(g, 0, lambda: it["prompt"], 0); res = grade(it, rep["text"], rep["finish"])
        if rep.get("error"): res["err"] = "api_error:" + rep["error"][:60]
        return dict(id=it["id"], type=it["type"], text=rep["text"], finish=rep["finish"], tokens_out=rep["tokens_out"], usd=rep["usd"], **res)
    with ThreadPoolExecutor(a.concurrency) as ex: rows = list(ex.map(one, items))
    json.dump(dict(label=a.label, model=a.model, spent=ad.spent(), rows=rows), open(os.path.join(a.out, f"{a.label}.math_qa.json"), "w"), indent=1)
    print(f"{a.label}: {sum(all(r['ok']) for r in rows)}/{len(rows)} items correct, spent {ad.spent():.4f} USD"); return ad, rows


STEPS = [("dy", r"dy"), ("t2", r"t2|t\^2|t\u00b2|t_2"), ("sqrt_t", r"sqrt|\bt\s*="), ("speed", r"speed|v\s*="), ("power", r"power")]
def failed_step(it, text):
    """HEURISTIC: for each stage take the last number after its keyword in the reply and compare to the recomputed value (3%); first mismatching stage = failed step; no parsable value anywhere = 'no_parse/cut'."""
    if not text or last_boxed(text) is None: return "no/cut"
    m = it["meta"]; true = dict(dy=m["dy"], t2=m["t2"], sqrt_t=m["t"], speed=m["speed"], power=m["power"]); seen = 0
    for name, kw in STEPS:
        hits = re.findall(r"(?:" + kw + r")[^0-9\-\n]{0,12}(-?\d+\.?\d*)", text, re.I)
        if not hits: continue
        seen += 1; v = float(hits[-1]); tv = true[name]
        if abs(v - tv) > max(0.03 * abs(tv), 0.06): return name
    return "final_division/other" if seen else "no_parse"
def med(x): x = sorted(x); n = len(x); return (x[n // 2] if n % 2 else (x[n // 2 - 1] + x[n // 2]) / 2) if x else float("nan")
def report(out, labels=None, suffix=""):
    fs = sorted(f for f in os.listdir(out) if f.endswith(".math_qa.json")); res = {}; its = {i["id"]: i for i in json.load(open(ITEMS))["items"]}
    for f in fs:
        d = json.load(open(os.path.join(out, f)))
        if (labels is None and (d["label"].endswith("_600") == (suffix == "_600"))) or (labels and d["label"] in labels): res[d["label"]] = d["rows"]
    L = ["Accuracy per item type (items fully correct; trig graded per value in the two right columns)", "", "| model | " + " | ".join(TYPES) + " | trig tan | trig cos | cut-off share | median tokens chain_given | median tokens chain_nogiven | top 3 error kinds |", "|" + "---|" * (len(TYPES) + 7)]
    steps = []
    for lab, rows in res.items():
        cells = [f"{sum(all(r['ok']) for r in rows if r['type'] == t)}/{sum(r['type'] == t for r in rows)}" for t in TYPES]
        tr = [r for r in rows if r["type"] == "trig"]; tan = sum(len(r["ok"]) > 0 and r["ok"][0] for r in tr); cs = sum(len(r["ok"]) > 1 and r["ok"][1] for r in tr)
        cut = sum(r["finish"] == "length" or r["err"] == "no_boxed_or_cut_off" for r in rows); errs = {}
        for r in rows:
            if r["err"]: errs[r["err"]] = errs.get(r["err"], 0) + 1
        top = ", ".join(f"{k} x{v}" for k, v in sorted(errs.items(), key=lambda kv: -kv[1])[:3]) or "-"
        mg = med([r["tokens_out"] for r in rows if r["type"] == "chain_given"]); mn = med([r["tokens_out"] for r in rows if r["type"] == "chain_nogiven"])
        L.append(f"| {lab} | " + " | ".join(cells) + f" | {tan}/{len(tr)} | {cs}/{len(tr)} | {cut}/{len(rows)} | {mg:.0f} | {mn:.0f} | {top} |")
        fs_ = {}
        for r in rows:
            if r["type"].startswith("chain") and not all(r["ok"]): k = failed_step(its[r["id"]], r["text"]); fs_[k] = fs_.get(k, 0) + 1
        steps.append(f"| {lab} | " + (", ".join(f"{k} x{v}" for k, v in sorted(fs_.items(), key=lambda kv: -kv[1])) or "-") + " |")
    L += ["", "Wrong chain items: first failing step (HEURISTIC: regex on numbers after dy / t2 / sqrt|t= / speed / power in the reply vs recomputed values, 3% tolerance; 'no/cut' = no boxed answer)", "", "| model | failed step counts |", "|---|---|"] + steps
    s = "\n".join(L); print(s); return s


# ---- dry-run ----
class Fake(http.server.BaseHTTPRequestHandler):
    items = {}; n = 0; lock = threading.Lock()
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); p = body["messages"][0]["content"]; assert self.headers.get("Authorization", "").startswith("Bearer ") and body["max_tokens"] == MAXTOK
        it = Fake.items[p]
        with Fake.lock: Fake.n += 1; n = Fake.n
        k = it["key"]; mode = int(it["id"][-1]) + len(it["id"]) + (2 if it["type"] == "chain_nogiven" else 0)
        wrong = [x * 1.2 + (3 if it["type"].startswith("chain") else 0) for x in k]
        if it["type"] == "chain_given" and mode % 4 == 1: wrong = [it["meta"]["speed"]]
        if mode % 5 == 0: txt, fin = "Step 1... I run out of space while computing the", "length"
        elif mode % 7 == 0: txt, fin = "The answer is " + " ".join(f"{x:.2f}" for x in k), "stop"
        elif mode % 3 == 0: txt, fin = "Reasoning...\n\\boxed{" + " ".join(f"{x:.2f}" for x in wrong) + "}", "stop"
        else: txt, fin = "Reasoning...\n\\boxed{" + " ".join(f"{x:.2f}" for x in k) + "}", "stop"
        js = {"choices": [{"message": {"content": txt}, "finish_reason": fin}], "usage": {"prompt_tokens": 400, "completion_tokens": 900}}
        d = json.dumps(js).encode(); self.send_response(200); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

def dry():
    items = gen(); Fake.items = {it["prompt"]: it for it in items}; ok = True
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start(); url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    os.environ["FAKE_KEY"] = "fake-not-a-secret"; tmp = tempfile.mkdtemp(prefix="mathqa-dry-")
    def check(n, c, i=""):
        nonlocal ok; ok &= bool(c); print(("PASS " if c else "FAIL ") + n, i)
    def args(label, cap): return argparse.Namespace(label=label, model="fake", base_url=url, price_in=0.15, price_out=0.60, max_usd=cap, extra_body="{}", temperature=0.2, backoff=0.1, concurrency=8, out=tmp, key_env="FAKE_KEY", free=False, no_key_fetch=True, max_tokens=2000)
    # key sanity: the engine formula reproduces stored keys, and a perfect answer grades right
    check("40 items, type counts", len(items) == 40 and [sum(i["type"] == t for i in items) for t in TYPES] == [8, 6, 6, 10, 10])
    check("chain keys valid (t2>0, power 10..100)", all(10 <= i["meta"]["power"] <= 100 and i["meta"]["t2"] > 0 for i in items if i["type"].startswith("chain")))
    ad, rows = run(args("dry_teacher", 0.50)); check("cost <= 0.50 and logged", 0 < ad.spent() <= 0.50 and os.path.getsize(os.path.join(tmp, "dry_teacher.cost.jsonl")) > 0, f"spent {ad.spent():.4f} USD, {Fake.n} requests")
    check("mix of right/wrong/no-boxed", any(all(r["ok"]) for r in rows) and any(not all(r["ok"]) for r in rows) and any(r["err"] == "no_boxed_or_cut_off" for r in rows))
    check("grader exact keys", all(all(grade(i, "\\boxed{" + " ".join(f"{x:.4f}" for x in i["key"]) + "}")["ok"]) for i in items))
    ad2, rows2 = run(args("dry_capped", 0.0006)); check("tiny cap refuses calls (STOP file)", sum(bool(r["err"] and r["err"].startswith("api_error")) for r in rows2) > 30 and os.path.exists(os.path.join(tmp, "dry_capped.STOP")) and ad2.spent() <= 0.0006, f"spent {ad2.spent():.5f}, refused {sum(bool(r['err'] and r['err'].startswith('api_error')) for r in rows2)}")
    print(); report(tmp); print("DRY-RUN", "OK" if ok else "FAILED"); shutil.rmtree(tmp, ignore_errors=True); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--dry-run", action="store_true"); sp = ap.add_subparsers(dest="cmd"); sp.add_parser("gen")
    r = sp.add_parser("run"); r.add_argument("--label", required=True); r.add_argument("--model", required=True); r.add_argument("--base-url", required=True); r.add_argument("--price-in", type=float, default=0.0); r.add_argument("--price-out", type=float, default=0.0)
    r.add_argument("--max-usd", type=float, default=0.50); r.add_argument("--extra-body", default="{}"); r.add_argument("--temperature", type=float, default=0.2); r.add_argument("--backoff", type=float, default=5.0); r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--max-tokens", type=int, default=2000); r.add_argument("--out", default=OUT); r.add_argument("--key-env", default="MISTRAL_API_KEY"); r.add_argument("--free", action="store_true", help="local server, no key, price 0"); r.add_argument("--no-key-fetch", action="store_true")
    p = sp.add_parser("report"); p.add_argument("--labels"); p.add_argument("--out", default=OUT); p.add_argument("--suffix", default="", help="_600 for the old 600-token files")
    a = ap.parse_args()
    if a.dry_run: dry()
    elif a.cmd == "gen": gen()
    elif a.cmd == "run":
        if not os.path.exists(ITEMS): gen()
        if not a.free and (a.price_in <= 0 or a.price_out <= 0): raise SystemExit("paid run needs --price-in/--price-out (or --free for a local server)")
        if a.free: a.price_in = a.price_out = 1e-9
        run(a)
    elif a.cmd == "report":
        s = report(a.out, a.labels.split(",") if a.labels else None, a.suffix); open(os.path.join(OUT, "math_qa_report.md" if not a.suffix else "math_qa_report_600.md"), "w").write("# math_qa report (max_tokens " + ("600" if a.suffix else "2000") + ")\n\n" + s + "\n")
    else: ap.print_help()
if __name__ == "__main__": main()
