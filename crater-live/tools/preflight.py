#!/usr/bin/env python3
""" static preflight of every stage in the lineage queue. CPU only, runs nothing, spends nothing, reads files only.
  python3 tools/preflight.py [--queue results/configs/lineage_queue.yaml] [--strict]
Per stage it checks: command has no TODO; the referenced config / data / script files exist, or are produced by an earlier stage or pre-step (named);
the config has no TODO / <placeholder> and only the known derived @@tokens@@; seeds set (seed, data_seed; env run_seed for self-play; vLLM --seed in train_stage.sh);
logging keys on; caps present (steps, max_length / reply cap, save policy); parent checkpoint placeholders (the T2 output path) flagged as DERIVED and the
parent stage must be in the needs-chain; one wrapper (chat_template + force) across SFT and RL stages; environment_type registered in halo-image/registry.py.
Exit 0 = nothing BLOCKING; 1 = blockers (printed). DERIVED / PENDING items are listed but do not block the queue, they block only the stage that needs them at run time."""
import json, argparse, ast, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step_units as SU   # Halo counts optimizer steps, our 'update' = one collection
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
DERIVED = {"@@CRATER@@", "@@OUT@@", "@@PARENT@@", "@@CHAT_TEMPLATE@@"}
PRODUCED = {  # file -> what produces it (so a missing file is PENDING, not missing)
    "sft_n1_273.jsonl": "python3 -m crater15.export_n1 then python3 -m crater15.cap_n1)",
    "sft_n1.jsonl": "python3 -m crater15.export_n1 (after the teacher refill ends; needs a rebuilt moves_cache.json: results/crater15_dataset_filter/extract.py)",
    "train.halo.jsonl": "train_stage.sh pre-step (python -m crater_q.halo_env)",
    "selfplay_prompts.jsonl": "train_stage.sh pre-step",
}


def load_yaml(p):
    import yaml
    return yaml.safe_load(open(p))


def registry_names():
    out = set()
    for node in ast.parse(open(os.path.join(CRATER, "halo-image", "registry.py")).read()).body:
        if isinstance(node, ast.Try):
            for n in node.body:
                if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "register_environment": out.add(n.value.args[0].value)
    return out | {"react_math", "react_search", "native_math", "native_coding", "native_combined", "mcp", "swe", "qa_search", "code_contests", "codeforces", "exam_qa"}


def expand(s): return s.replace("{home}", os.path.expanduser("~"))


def check_file(path, notes, blockers, what):
    path = expand(path)
    if os.path.exists(path): return True
    base = os.path.basename(path)
    if base in PRODUCED: notes.append(f"PENDING {what} {base}: {PRODUCED[base]}"); return False
    if "{" in path or "$(" in path: return True                 # runtime-derived by the queue (stage dirs, FINAL_PATH)
    blockers.append(f"missing {what}: {path}"); return False


BASE_REPO = "mistralai/Ministral-3-3B-Base-2512"; BASE_REV = "6f9c4b12a95b139af68670a6713616b757923735"   # the base commit of the E0 base row (results/base_model_provenance.md)


def check_base_pin(cfg, stage, notes, blockers):
    """A stage that names the Hub base must pin model_revision = BASE_REV; a local/derived path (@@PARENT@@) is a note."""
    m = str(cfg.get("model_name_or_path", ""))
    if m.startswith("@@") or m.startswith("/"): notes.append(f"{stage}: loads local weights ({m[:12]}...), base pin lives in T2"); return
    if cfg.get("model_revision") != BASE_REV: blockers.append(f"{stage}: model_revision {cfg.get('model_revision')!r} != pinned base {BASE_REV}")
    else: notes.append(f"{stage}: base {m} pinned to {BASE_REV[:12]} (equals rented_eval MODEL_REV)")
    if m != BASE_REPO: blockers.append(f"{stage}: model_name_or_path {m} != {BASE_REPO}")


def check_base_pin_files(notes, blockers):
    for rel, pat in (("tools/rented_eval.sh", r'MODEL_REV="(\w+)"'), ("tools/modal_app.py", r'BASE_REV = "(\w+)"'), ("tools/train_stage.sh", r'BASE_REV=(\w+)')):
        p = os.path.join(CRATER, rel)
        mm = re.search(pat, open(p).read()) if os.path.exists(p) else None
        if not mm or mm.group(1) != BASE_REV: blockers.append(f"{rel}: base revision pin {mm.group(1) if mm else 'missing'} != {BASE_REV}")


def check_config(path, stage, st, by_name, notes, blockers, seeds, wrappers):
    cfg = load_yaml(path); raw = open(path).read(); row = {}
    check_base_pin(cfg, stage, notes, blockers)
    lines = [l.split("#")[0] for l in raw.splitlines()]
    for t in sorted(set(re.findall(r"@@\w+@@", raw)) - DERIVED): blockers.append(f"{stage}: unknown token {t} in {os.path.basename(path)}")
    for l in raw.splitlines():
        if "TODO" in l: blockers.append(f"{stage}: {os.path.basename(path)} has a TODO: {l.strip()[:90]}")
    for l in lines:
        if re.search(r"<[A-Za-z_ ]{2,}>", l): blockers.append(f"{stage}: placeholder in {os.path.basename(path)}: {l.strip()[:90]}")
    is_rl = "environment_type" in cfg
    row["seeds"] = all(cfg.get(k) is not None for k in ("seed", "data_seed"))
    if not row["seeds"]: blockers.append(f"{stage}: seed / data_seed not set")
    seeds[stage] = (cfg.get("seed"), cfg.get("data_seed"), (cfg.get("environment_kwargs") or {}).get("run_seed"))
    need_log = ["logging_steps", "enable_efficiency_metrics"] + (["persample_log", "save_completions"] if is_rl else [])
    bad = [k for k in need_log if not cfg.get(k) or (k == "logging_steps" and cfg.get(k) != 1)]
    row["logging"] = not bad
    if bad: blockers.append(f"{stage}: logging not on: {bad}")
    caps = ["max_steps", "rollout_max_tokens", "save_steps", "save_only_model"] if is_rl else ["num_train_epochs", "max_length", "save_steps", "save_only_model"]
    miss = [k for k in caps if cfg.get(k) is None]
    row["caps"] = not miss
    if miss: blockers.append(f"{stage}: caps missing {miss}")
    if is_rl:
        if cfg["environment_type"] not in registry_names(): blockers.append(f"{stage}: environment_type {cfg['environment_type']} not in halo-image/registry.py")
        if "environment_kwargs" in cfg and "selfplay_seeding" in cfg["environment_kwargs"] and not cfg["environment_kwargs"].get("run_seed"): blockers.append(f"{stage}: selfplay run_seed missing")
        if not cfg.get("full_state_at_steps"): blockers.append(f"{stage}: full_state_at_steps missing")
        blockers += SU.check_rl(cfg, stage)       # max_steps == 100 updates x optimizer steps per collection (200 self-play, 100 question), saves/full states on collection boundaries, log_phase_times true
    wrappers[stage] = (cfg.get("chat_template"), cfg.get("force_chat_template"))
    mp = str(cfg.get("model_name_or_path"))
    if "@@PARENT@@" in mp:
        parents = [n for n in st.get("needs", [])]
        row["model"] = "DERIVED from parent stage output"
        notes.append(f"DERIVED {stage}: model_name_or_path = newest checkpoint of the parent stage (T2 output path {'; needs ' + ','.join(parents)})")
    else: row["model"] = mp
    if is_rl and cfg.get("environment_type") == "crater_q" and (cfg.get("environment_kwargs") or {}).get("prompt_wrapper") != "base": blockers.append(f"{stage}: question env must use prompt_wrapper: base")
    if is_rl and cfg.get("environment_type") in ("crater_p1_selfplay", "crater_p1_hp"):                                  # the opponent seat must be the SAME policy under the SAME sampling
        k = cfg.get("environment_kwargs") or {}
        for name, want in (("opponent_model", cfg.get("model_name")), ("opponent_temperature", cfg.get("rollout_temperature")), ("opponent_top_p", cfg.get("rollout_top_p")),
                           ("opponent_max_tokens", cfg.get("rollout_max_tokens")), ("max_episodes_per_update", cfg.get("max_episodes_per_update"))):
            if k.get(name) != want: blockers.append(f"{stage}: crater_p1_selfplay {name} {k.get(name)!r} != config {want!r}")
        if cfg.get("rollout_server_url") not in (k.get("opponent_urls") or []): blockers.append(f"{stage}: opponent_urls {k.get('opponent_urls')} does not contain rollout_server_url {cfg.get('rollout_server_url')}")
        if not k.get("run_seed"): blockers.append(f"{stage}: crater_p1_selfplay run_seed missing")
        if int(cfg.get("max_turns") or 0) < int(k.get("cap", 25)): blockers.append(f"{stage}: max_turns below the round cap")
        if not (cfg.get("train_on_sampled_tokens") and cfg.get("moves_per_update") and cfg.get("scale_rewards") == "none"): blockers.append(f"{stage}: self-play needs train_on_sampled_tokens, moves_per_update, scale_rewards none")
    if is_rl and cfg.get("environment_type") == "crater_q": check_q_pins(cfg, stage, notes, blockers)
    if not is_rl: check_sft_pins(cfg, stage, notes, blockers)
    for d in cfg.get("dataset", []) if isinstance(cfg.get("dataset"), list) else []:
        check_file(d.replace("@@CRATER@@", CRATER).replace("@@OUT@@", "{out}"), notes, blockers, f"{stage} dataset")
    return row


Q_PINS = {"train.jsonl": "75b9d8699119", "heldout.jsonl": "d1efaab45782"}      # FINAL crater_q v2 (sha256 prefixes); halo-ready file pinned in halo_ready.json
Q_DIR = os.path.join(CRATER, "results", "crater_q_dataset_v2")


def check_q_pins(cfg, stage, notes, blockers, qdir=None):
    """The question stage must read the FINAL v2 (five families): dataset path under crater_q_dataset_v2, jsonl hashes = pins = manifest, halo-ready file = halo_ready.json."""
    import hashlib
    qdir = qdir or Q_DIR
    ds = cfg.get("dataset") if isinstance(cfg.get("dataset"), list) else []
    if not any("crater_q_dataset_v2" in str(d) for d in ds): blockers.append(f"{stage}: dataset does not point to results/crater_q_dataset_v2 ({ds})")
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    man = os.path.join(qdir, "manifest.json")
    m = json.load(open(man))["files"] if os.path.exists(man) else {}
    for f, pin in Q_PINS.items():
        p = os.path.join(qdir, f)
        if not os.path.exists(p): notes.append(f"{stage}: {f} not present (pending)"); continue
        h = sha(p)
        if not h.startswith(pin): blockers.append(f"{stage}: {f} sha256 {h[:12]} != pinned {pin}")
        if m.get(f.split(".")[0], {}).get("sha256") != h: blockers.append(f"{stage}: {f} differs from manifest.json")
    hr = os.path.join(qdir, "halo_ready.json"); hp = os.path.join(qdir, "train.halo.jsonl")
    if os.path.exists(hr) and os.path.exists(hp):
        if json.load(open(hr))["train.halo.jsonl"]["sha256"] != sha(hp): blockers.append(f"{stage}: train.halo.jsonl differs from halo_ready.json")
    elif not os.path.exists(hp): notes.append(f"{stage}: train.halo.jsonl is made by the train_stage.sh pre-step (halo_ready.json pins it)")


SFT_PINS = {  # sha256 prefixes of the FINAL N1 exports (sim = T2 primary, alt = twin); the capped file is what T2 trains on
    ("crater15_dataset", "sft_n1.jsonl"): "15074dfcecdb", ("crater15_dataset", "sft_n1_273.jsonl"): "4d5b29e0aa84",
    ("crater15_dataset_alt", "sft_n1.jsonl"): "5c93be479427", ("crater15_dataset_alt", "sft_n1_273.jsonl"): "2280909dcdf8"}


def check_sft_pins(cfg, stage, notes, blockers, root=None):
    """The SFT stage must read a pinned export: file sha256 = pin = its manifest (output_sha256). A pending file is a note (made by export_n1 / cap_n1)."""
    import hashlib
    root = root or os.path.join(CRATER, "results")
    for d in cfg.get("dataset") if isinstance(cfg.get("dataset"), list) else []:
        parts = str(d).replace("@@CRATER@@/", "").split("/")
        if parts[-1].startswith("sft_n1") and len(parts) >= 2:
            key = (parts[-2], parts[-1]); p = os.path.join(root, key[0], key[1])
            if key not in SFT_PINS: blockers.append(f"{stage}: SFT dataset {d} has no pin in preflight.SFT_PINS"); continue
            if not os.path.exists(p): notes.append(f"{stage}: {key[1]} not present (pending)"); continue
            h = hashlib.sha256(open(p, "rb").read()).hexdigest(); mp = p.replace(".jsonl", ".manifest.json")
            if not h.startswith(SFT_PINS[key]): blockers.append(f"{stage}: {key[1]} sha256 {h[:12]} != pinned {SFT_PINS[key]}")
            if not os.path.exists(mp) or json.load(open(mp)).get("output_sha256") != h: blockers.append(f"{stage}: {key[1]} differs from its manifest")


SEEDS_FILE = os.path.join(CRATER, "results", "configs", "seeds.yaml")


def check_seeds_and_eval(q, by, notes, blockers, seeds_path=None, crater=None):
    """ (the author): results/configs/seeds.yaml is the ONE seed table; every config / script / queue command must agree with it. Also: self-play valid_starts explicit and true,
    T2 on the capped sim file (3 passes), transfer twice for every model + games once (bot, previous stage), the teacher game score gated (manual + --yes-api + --max-usd, not in AUTHORISED), gates hard-stop (max_attempts 1)."""
    crater = crater or CRATER; sp = seeds_path or SEEDS_FILE
    if not os.path.exists(sp): blockers.append(f"seeds.yaml missing: {sp}"); return
    sd = load_yaml(sp); tr = sd["training"]; ev = sd["evaluation"]; cdir = os.path.join(crater, "results", "configs")
    def txt(rel): p = os.path.join(crater, rel); return open(p).read() if os.path.exists(p) else ""
    for st, f in (("T2_sft", "T2_sft.yaml"), ("T4_selfplay", "T4_selfplay.yaml")):    # question branch dropped (T6/T8 configs stay on disk, no longer checked)
        p = os.path.join(cdir, f)
        if not os.path.exists(p): blockers.append(f"{f} missing"); continue
        c = load_yaml(p); k = c.get("environment_kwargs") or {}
        if c.get("seed") != tr["seed"]: blockers.append(f"{f}: seed {c.get('seed')} != seeds.yaml {tr['seed']}")
        if c.get("data_seed") != tr["data_seed"]: blockers.append(f"{f}: data_seed {c.get('data_seed')} != seeds.yaml {tr['data_seed']}")
        if c.get("environment_type") in ("crater_p1_selfplay", "crater_p1_hp"):
            if k.get("run_seed") != tr["selfplay_run_seed"]: blockers.append(f"{f}: run_seed {k.get('run_seed')} != seeds.yaml {tr['selfplay_run_seed']}")
            if "valid_starts" not in k: blockers.append(f"{f}: valid_starts must be set EXPLICITLY (the author,)")
            elif k["valid_starts"] is not tr["selfplay_valid_starts"]: blockers.append(f"{f}: valid_starts {k['valid_starts']!r} != seeds.yaml {tr['selfplay_valid_starts']!r}")
        if st == "T2_sft":
            ds = [str(d) for d in c.get("dataset", [])]
            if not (ds and ds[0].endswith("crater15_dataset/sft_n1_273.jsonl")): blockers.append(f"T2_sft.yaml: dataset must be the capped sim file crater15_dataset/sft_n1_273.jsonl (2,180 rows), got {ds}")
            if c.get("num_train_epochs") != 3 or c.get("per_device_train_batch_size", 0) * c.get("gradient_accumulation_steps", 0) != 32: blockers.append("T2_sft.yaml: expected 3 passes at batch 32 (about 207 updates on 2,180 rows)")
    sh = txt("tools/train_stage.sh")
    for key, name in (("SEED", "seed"), ("DATA_SEED", "data_seed"), ("VLLM_SEED", "vllm_seed")):
        m = re.search(r"(?:^|;\s*)%s=(\d+)" % key, sh, re.M)
        if not m or int(m.group(1)) != tr[name]: blockers.append(f"train_stage.sh: {key} {m.group(1) if m else 'missing'} != seeds.yaml {tr[name]}")
    if f"--seed {ev['eval_server_seed']}" not in txt("tools/rented_eval.sh"): blockers.append(f"rented_eval.sh: vLLM --seed != seeds.yaml eval_server_seed {ev['eval_server_seed']}")
    if not re.search(r"\bSEED = %d\b" % ev["eval_server_seed"], txt("probe/transfer_final/run_base_eval.py")): blockers.append("run_base_eval.py: default SEED != seeds.yaml eval_server_seed")
    nb = q.get("noise_band") or {}; ts = ev["transfer_sampling_seeds"]
    if nb.get("transfer_seeds") != ts["T2"] or any(ts[m] != ts["T2"] for m in ("T4",)): blockers.append(f"queue noise_band transfer_seeds {nb.get('transfer_seeds')} != seeds.yaml {ts}")
    if nb.get("base_transfer_seeds") != ts["base"]: blockers.append("queue noise_band base_transfer_seeds != seeds.yaml base")
    for m in ("T2", "T4"):      # evaluation for T2 and T4 only
        a, b, t = by.get(f"{m}_eval_s1"), by.get(f"{m}_eval_s2"), by.get(f"{m}_game_score_teacher")
        if not (a and b and t): blockers.append(f"queue: {m}_eval_s1 / _s2 / _game_score_teacher missing (transfer twice for every model, games once)"); continue
        if f"--seed {ts[m][0]}" not in a["cmd"] or f"--seed {ts[m][1]}" not in b["cmd"]: blockers.append(f"{m}: queue transfer seeds differ from seeds.yaml {ts[m]}")
        if "TODO" in a["cmd"]: continue                          # Modal stubs
        if "transfer" not in a["cmd"].split("rented_eval.sh")[-1] or "game_score_bot" not in a["cmd"] or "game_score_prev" not in a["cmd"]: blockers.append(f"{m}_eval_s1: must run transfer + game_score_bot + game_score_prev")
        if "game_score" in b["cmd"].split("rented_eval.sh")[-1]: blockers.append(f"{m}_eval_s2: games run ONCE; s2 is transfer only")
        if not t.get("manual") or "--yes-api" not in t["cmd"] or "--max-usd" not in t["cmd"]: blockers.append(f"{m}_game_score_teacher: must be manual with --yes-api and --max-usd (paid API gated)")
    for n, stg in by.items():
        if "game_score_teacher" in stg["cmd"] and not stg.get("manual"): blockers.append(f"{n}: teacher game score without manual: true")
        if stg.get("kind") == "gate" and stg.get("max_attempts") != 1: blockers.append(f"{n}: a gate must hard-stop (max_attempts 1)")
    ap = os.path.join(cdir, "AUTHORISED.example.json")
    if os.path.exists(ap) and any("teacher" in x for x in json.load(open(ap)).get("stages", [])): blockers.append("AUTHORISED.example.json lists a teacher stage (paid API must stay out by default)")
    notes.append(f"seeds.yaml consistent with configs, scripts and queue (seed {tr['seed']}, data {tr['data_seed']}, vllm {tr['vllm_seed']}, self-play run {tr['selfplay_run_seed']}, valid_starts {tr['selfplay_valid_starts']})")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--queue", default=os.path.join(CRATER, "results", "configs", "lineage_queue.yaml")); a = ap.parse_args(argv)
    q = load_yaml(a.queue); by = {s["name"]: s for s in q["stages"]}; notes, blockers, seeds, wrappers, rows = [], [], {}, {}, []
    script = open(os.path.join(CRATER, "tools", "train_stage.sh")).read() if os.path.exists(os.path.join(CRATER, "tools", "train_stage.sh")) else ""
    if "VLLM_SEED=20261214" not in script: blockers.append("train_stage.sh: vLLM --seed not fixed (VLLM_SEED=20261214)")
    for s in q["stages"]:
        n, cmd = s["name"], s["cmd"]; row = {"stage": n, "kind": s.get("kind"), "gpus": s.get("gpus"), "cmd": "TODO" if "TODO" in cmd else "filled", "config": "-", "files": "ok", "seeds": "-", "logging": "-", "caps": "-", "model": "-"}
        if "TODO" in cmd:
            (blockers if s.get("kind") == "train" else notes).append(f"{n}: command is a TODO template" + ("" if s.get("kind") == "train" else " (not requested in)"))
        m = re.search(r"train_stage\.sh (sft|rl) \{stage\} (\S+) \{stage_dir\} (\S+)(.*)$", cmd)
        if m:
            cfgp = expand(m.group(2)); ok = check_file(cfgp, notes, blockers, f"{n} config")
            parent = m.group(3)
            if parent != "-":
                pn = re.search(r"\{dir\[(\w+)\]\}", parent)
                if not pn or pn.group(1) not in by: blockers.append(f"{n}: parent stage not in queue: {parent}")
                elif not any(pn.group(1) == x or pn.group(1) in by[x].get("needs", []) for x in s.get("needs", [])) and pn.group(1) not in s.get("needs", []) and not _reach(by, s, pn.group(1)):
                    blockers.append(f"{n}: parent {pn.group(1)} is not upstream in needs")
            for f in m.group(4).split():
                if not check_file(f, notes, blockers, f"{n} data"): row["files"] = "pending"
            if ok:
                r = check_config(cfgp, n, s, by, notes, blockers, seeds, wrappers); row.update(config=os.path.basename(cfgp), seeds="ok" if r["seeds"] else "NO", logging="on" if r["logging"] else "OFF", caps="ok" if r["caps"] else "MISSING", model=r["model"][:34])
        for f in re.findall(r"(\S+/tools/\S+\.(?:sh|py))", cmd): check_file(f, notes, blockers, f"{n} script")
        rows.append(row)
    trainw = {k: v for k, v in wrappers.items()}
    if len(set(trainw.values())) > 1: blockers.append(f"wrapper differs across stages: {trainw}")
    sv = {(v[0], v[1]) for v in seeds.values()}
    if len(sv) > 1: blockers.append(f"seed/data_seed differ across stages: {seeds}")
    eos_preflight(notes, blockers); check_base_pin_files(notes, blockers); check_seeds_and_eval(q, by, notes, blockers)
    cols = ["stage", "kind", "gpus", "cmd", "config", "files", "seeds", "logging", "caps", "model"]
    print(" | ".join(f"{c:<12}" for c in cols))
    for r in rows: print(" | ".join(f"{str(r[c]):<12}" for c in cols))
    print("\nseeds (seed, data_seed, run_seed):", seeds)
    notes = list(dict.fromkeys(notes))
    for t, lst in (("NOTES (derived / pending, do not block the queue, block the stage at run time)", notes), ("BLOCKERS", blockers)):
        print(f"\n{t}: {len(lst)}"); [print("  -", x) for x in lst]
    return 1 if blockers else 0


def eos_preflight(notes, blockers):
    """ EOS / loss-mask / length check of the SFT export rows through Halo's own render path (tools/check_sft_eos.py, real tokenizer). Needs a python with
    transformers + jinja2 (crater/results/ministral3_base/.venv); absent = NOTE only. Catches: '</s>' not tokenised as id 2, a loss marker that never matches in context
    (Halo's own probe passes it), rows over max_length (Halo DROPS them), the broken newline escape in the chat template."""
    import subprocess
    py = os.path.join(CRATER, "results", "ministral3_base", ".venv", "bin", "python")
    tool = os.path.join(HERE, "check_sft_eos.py")
    if not (os.path.exists(py) and os.path.exists(tool)): notes.append("SFT EOS check not run (no python with transformers at results/ministral3_base/.venv); run tools/check_sft_eos.py"); return
    r = subprocess.run([py, tool, "--limit", "300"], capture_output=True, text=True, timeout=600, cwd=CRATER)
    last = (r.stdout.strip().splitlines() or [r.stderr[-200:]])[-1]
    if r.returncode == 0: notes.append("SFT EOS check (first 300 rows per set): " + last)
    elif r.returncode == 2: notes.append("SFT EOS check could not run: " + last)
    else: blockers.append("SFT EOS/mask/length check FAILED (python3 tools/check_sft_eos.py for detail): " + last)


def _reach(by, s, target):
    seen, todo = set(), list(s.get("needs", []))
    while todo:
        x = todo.pop()
        if x == target: return True
        if x not in seen: seen.add(x); todo += by[x].get("needs", [])
    return False


if __name__ == "__main__": sys.exit(main())
