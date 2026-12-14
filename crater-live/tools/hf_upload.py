#!/usr/bin/env python3
"""hf_upload.py the author: 'dump the models/checkpoints on HF and eval locally afterwards'). NOT RUN against the real Hub by its author (CPU tests use a stub hub).

  hf_upload.py upload  --stage T2_sft --stage-dir D [--owner OWNER | --repo-id OWNER/NAME] [--public] [--prune yes|no] [--dry-run] [--retries 5]
        uploads the FINAL weights (repo root) and the weights-only curve checkpoints (ckpt/step-NNNN/) of one stage, a model card README.md and config.yaml (only if the scrub is clean),
        then VERIFIES (repo file list: size + LFS sha256 against the local files). Exit 0 = uploaded AND verified. Exit 1 = anything else: the stage itself still passed, the weights then live ONLY on the Volume
        (the message says so; a warning file is written next to the stage). NEVER uploaded: optimizer/rng/full state, GPQA, tokens. Never deletes the only copy: --prune yes removes only VERIFIED
        intermediate weights-only checkpoint dirs (never the final, never a dir with optimizer/rng files); default no.
  hf_upload.py proof --stage T2_sft --stage-dir D --owner O --pull-dest DIR upload to the PRIVATE test repo O/crater-upload-test (never public), verify, pull back, verify the pulled copy, print upload_mb_s.
  hf_upload.py verify-dir --repo-id R --revision V --dest DIR     (used by hf_pull.sh) every file of the repo revision present in DIR with equal size and sha256.
Repo names (launch sheet section 2): crater-t2-sft, crater-t4-selfplay, crater-t6-qa, crater-t8-selfplay. Private unless --public (the author's word, after the scrub). Token: env HF_TOKEN (Modal secret hf-token, by name only).
The hub is `huggingface_hub.HfApi` (imported lazily); tests pass a stub with create_repo / upload_folder / list_repo_tree."""
import argparse, fnmatch, glob, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_NAMES = {"T2_sft": "crater-t2-sft", "T4_selfplay": "crater-t4-selfplay", "T6_question": "crater-t6-qa", "T8_selfplay": "crater-t8-selfplay", "T4b_selfplay_base": "crater-t4b-selfplay-base", "A1_condensed_sft": "crater-a1-condensed", "T4c_selfplay_hp": "crater-t4c-selfplay-hp", "T4c60_selfplay_hp": "crater-t4c60-selfplay-hp", "A2_moveonly_sft": "crater-a2-moveonly"}
BASE_MODEL, BASE_REV = "mistralai/Ministral-3-3B-Base-2512", "6f9c4b12a95b139af68670a6713616b757923735"
ALLOW = ["*.safetensors", "*.json", "*.jinja", "tokenizer*", "tekken.json", "*.model"]
DENY = ["optimizer*", "scheduler*", "rng_state*", "*.pt", "full_state*", "*.FAILED", "*.tmp", "training_args.bin", "trainer_state.json.*", "*gpqa*"]   # heavy/private: never uploaded
HEAVY = ("optimizer.pt", "optimizer.bin", "optimizer_meta.pt", "optimizer_shard_*.pt", "rng_state*", "full_state*")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def _match(name, pats): return any(fnmatch.fnmatch(name, p) for p in pats)
def uploadable(rel): return _match(os.path.basename(rel), ALLOW) and not _match(os.path.basename(rel), DENY)


def local_files(folder):
    """{relative path: abs path} of the uploadable files of one checkpoint dir (top level only: weights, tokenizer, config)."""
    return {n: os.path.join(folder, n) for n in sorted(os.listdir(folder)) if os.path.isfile(os.path.join(folder, n)) and uploadable(n)}


def ckpt_step(p):
    m = re.search(r"checkpoint-(\d+)$", p.rstrip("/")); return int(m.group(1)) if m else -1


def plan(stage_dir):
    """-> (final_dir or None, [intermediate dirs]). final = FINAL_PATH, else the newest checkpoint-*."""
    ck = sorted(glob.glob(os.path.join(stage_dir, "ckpt", "checkpoint-*")), key=ckpt_step)
    ck = [c for c in ck if os.path.isdir(c) and any(f.endswith(".safetensors") for f in os.listdir(c))]
    fp = os.path.join(stage_dir, "FINAL_PATH"); final = open(fp).read().strip() if os.path.exists(fp) else (ck[-1] if ck else None)
    final = os.path.realpath(final) if final else None
    return final, [c for c in ck if os.path.realpath(c) != final]


def model_card(stage, repo, final, steps, base_model=BASE_MODEL, base_rev=BASE_REV, cfg_name="config.yaml"):
    return f"""---
license: apache-2.0
base_model: {base_model}
tags: [halo, crater, {stage}]
---
# {repo.split('/')[-1]}

Halo competition. Trained with Halo (stage `{stage}` of the Crater lineage). Base model: Ministral 3 3B Base 2512 (`{base_model}`) at revision `{base_rev}`.

- Stage: `{stage}`; final checkpoint: `{os.path.basename(final) if final else 'n/a'}` (repo root).
- Curve checkpoints (weights only): {', '.join(f'`ckpt/step-{s:04d}/`' for s in steps) if steps else 'none'}.
- Training config: `{cfg_name}` (resolved config of this stage, scrubbed).
- Weights only. No optimizer or training state is published. Licence: Apache 2.0 (as the base model).
"""


def scrub_ok(paths, run=subprocess.run):
    r = run([sys.executable, "-I", os.path.join(HERE, "scrub_for_public.py"), *paths], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout or "")[-400:]


def get_api(token=None):
    from huggingface_hub import HfApi   # lazy: the CPU tests never import it
    return HfApi(token=token or os.environ.get("HF_TOKEN"))


def retry(fn, tries=5, sleep=time.sleep, what="call"):
    last = None
    for i in range(tries):
        try: return fn()
        except Exception as e:
            last = e; print(f"[hf_upload] {what} failed ({type(e).__name__}: {str(e)[:200]}), try {i + 1}/{tries}", flush=True)
            if i < tries - 1: sleep(min(60, 2 ** (i + 2)))
    raise last


def remote_index(api, repo, revision=None):
    """{path: (size, lfs_sha256 or None)} of a repo revision."""
    out = {}
    for e in api.list_repo_tree(repo, recursive=True, revision=revision):
        if getattr(e, "path", None) is None or e.__class__.__name__.lower().startswith("repofolder") or getattr(e, "size", None) is None: continue
        lfs = getattr(e, "lfs", None); sha = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
        out[e.path] = (e.size, sha)
    return out


def verify(api, repo, expected, revision=None):
    """expected {repo path: local abs path}. -> (ok, [problems])"""
    idx = remote_index(api, repo, revision); bad = []
    for rp, lp in expected.items():
        if rp not in idx: bad.append(f"missing in repo: {rp}"); continue
        size, sha = idx[rp]
        if size != os.path.getsize(lp): bad.append(f"size differs: {rp} remote {size} local {os.path.getsize(lp)}"); continue
        if sha is not None and sha != sha256_file(lp): bad.append(f"sha256 differs: {rp}")
        elif sha is None and rp.endswith(".safetensors"): bad.append(f"no LFS sha256 for a weights file: {rp}")
    return not bad, bad


def prune_verified(intermediates, verified_names):
    """removes VERIFIED intermediate weights-only dirs only; refuses a dir with optimizer/rng/full-state files. Returns removed list."""
    gone = []
    if os.environ.get("CRATER_ALLOW_PRUNE") != "1": return gone      # (the author): NOTHING is deleted until he says so after reading the closing checklist: pruning needs this env var on top of --prune yes
    for d in intermediates:
        names = os.listdir(d)
        if os.path.basename(d) not in verified_names or any(_match(n, HEAVY) for n in names): continue
        shutil.rmtree(d); gone.append(d)
    return gone


CURVE_STEPS = {"T2_sft": [25, 100], "T4_selfplay": [100, 160], "T4b_selfplay_base": [100], "A1_condensed_sft": [], "A2_moveonly_sft": [], "T4c_selfplay_hp": [], "T4c60_selfplay_hp": []}   # REVISED PRIVATE SET: T2 step 25 (T4 parent) + step 100 + final; T4 updates 50 (= step 100) and 80 (= step 160) + final; T4b one mid ckpt (step 100 = update 50) + final; A1/A2 final only.
_OLD_CURVE_STEPS = {"T2_sft": [100], "T4_selfplay": [80, 160], "T4b_selfplay_base": []}   # (before 319)   # private HF budget ~80 GB (fp32 ckpt 15.4 GB): T2 final + T2 step 100, T4 final + updates 40 and 80 (= optimizer steps 80, 160); all other curve checkpoints stay on the Volume (never deleted)
MAX_BYTES = 50_000_000_000   # per stage cap on bytes uploaded (weights): T2 30.8 GB, T4 46.2 GB; a selection above it drops curve checkpoints from the end


def upload_stage(stage, stage_dir, repo_id, public=False, prune=False, dry=False, api=None, retries=5, sleep=time.sleep, scrub=scrub_ok, base_model=BASE_MODEL, base_rev=BASE_REV, curve_steps="default", max_bytes=MAX_BYTES):
    stage_dir = os.path.abspath(stage_dir); res = {"stage": stage, "repo": repo_id, "ok": False, "uploaded": [], "problems": [], "pruned": [], "config_published": False, "public": bool(public)}
    final, inter = plan(stage_dir)
    if not final: res["problems"].append("no checkpoint with weights under ckpt/"); return res
    all_inter = inter; res["left_on_volume"] = []
    if curve_steps == "default": curve_steps = CURVE_STEPS.get(stage)      # None = every curve checkpoint (old behaviour, used by tests / other stages)
    if curve_steps is not None: inter = [d for d in inter if ckpt_step(d) in curve_steps]
    if max_bytes:
        tot = sum(os.path.getsize(p) for p in local_files(final).values() if p.endswith(".safetensors")) if final else 0; keep = []
        for d in inter:
            sz = sum(os.path.getsize(p) for p in local_files(d).values() if p.endswith(".safetensors"))
            if tot + sz <= max_bytes: keep.append(d); tot += sz
        inter = keep
    res["left_on_volume"] = [os.path.basename(d) for d in all_inter if d not in inter]
    expected = {n: p for n, p in local_files(final).items()}                                   # final -> repo root
    steps = []
    for d in inter:
        s = ckpt_step(d); steps.append(s)
        for n, p in local_files(d).items():
            if n.endswith(".safetensors") or n == "config.json": expected[f"ckpt/step-{s:04d}/{n}"] = p
    if not any(k.endswith(".safetensors") for k in expected if "/" not in k): res["problems"].append("final checkpoint has no .safetensors"); return res
    res["files"] = {k: os.path.getsize(v) for k, v in expected.items()}
    with tempfile.TemporaryDirectory() as t:                                                     # model card + config: scrubbed; weights are binary and are not scrubbed
        card = os.path.join(t, "README.md"); open(card, "w").write(model_card(stage, repo_id, final, steps, base_model, base_rev))
        cfg_src = os.path.join(stage_dir, "config.yaml"); cfg = None
        if os.path.exists(cfg_src):
            cfg = os.path.join(t, "config.yaml"); shutil.copy(cfg_src, cfg)
        clean, why = scrub([p for p in (card, cfg) if p])
        if not clean:
            res["problems"].append("scrub found issues in README/config: config.yaml NOT published, minimal card only (" + why.replace("\n", " ")[:200] + ")"); cfg = None
            open(card, "w").write(model_card(stage, repo_id, final, steps, base_model, base_rev, cfg_name="(withheld)"))
            clean2, _ = scrub([card])
            if not clean2: res["problems"].append("card itself not clean: nothing uploaded"); return res
        res["config_published"] = bool(cfg)
        extra = {"README.md": card, **({"config.yaml": cfg} if cfg else {})}
        if dry:
            res.update(ok=True, dry_run=True, would_upload=sorted(list(expected) + list(extra))); return res
        api = api or get_api(); t_up = time.time()
        try:
            retry(lambda: api.create_repo(repo_id, private=not public, exist_ok=True, repo_type="model"), retries, sleep, "create_repo")
            retry(lambda: api.upload_folder(folder_path=final, path_in_repo=".", repo_id=repo_id, allow_patterns=ALLOW, ignore_patterns=DENY, commit_message=f"{stage}: final weights"), retries, sleep, "upload final")
            for d in inter:
                s = ckpt_step(d)
                retry(lambda d=d, s=s: api.upload_folder(folder_path=d, path_in_repo=f"ckpt/step-{s:04d}", repo_id=repo_id, allow_patterns=["*.safetensors", "*.json", "*.model"], ignore_patterns=DENY, commit_message=f"{stage}: step {s}"), retries, sleep, f"upload step {s}")
            for n, p in extra.items():
                retry(lambda n=n, p=p: api.upload_file(path_or_fileobj=p, path_in_repo=n, repo_id=repo_id, commit_message=f"{stage}: {n}"), retries, sleep, f"upload {n}")
        except Exception as e:
            res["problems"].append(f"upload failed: {type(e).__name__}: {str(e)[:300]}"); return res
        res["upload_s"] = round(time.time() - t_up, 1); res["upload_bytes"] = sum(os.path.getsize(v) for v in {**expected, **extra}.values())
        res["upload_mb_s"] = round(res["upload_bytes"] / 1e6 / max(res["upload_s"], 0.1), 1)   # measured.json key upload_mb_s (includes the retries)
        t_v = time.time(); ok, bad = verify(api, repo_id, {**expected, **extra}); res["verify_s"] = round(time.time() - t_v, 1)
        res["problems"] += bad; res["ok"] = ok; res["uploaded"] = sorted(expected)
    if ok and prune:
        res["pruned"] = prune_verified(inter, {os.path.basename(d) for d in inter})   # only the uploaded+verified ones (all_inter not listed: never prunes a non-uploaded dir)      # only after the whole repo verified, only intermediates
    return res


CKPT_ALLOW = ["*.safetensors", "config.json", "generation_config.json", "tekken.json", "tokenizer*", "params.json", "model.safetensors.index.json", "*.jinja"]   # weights + tokenizer/config only; NEVER trainer_state.json, logs, optimizer/rng/full state
CKPT_SETTLE_S = 600   # a checkpoint dir counts as complete only when every file is older than this (the trainer may still be writing / demoting it)


def ckpt_files(folder):
    return {n: os.path.join(folder, n) for n in sorted(os.listdir(folder)) if os.path.isfile(os.path.join(folder, n)) and _match(n, CKPT_ALLOW) and not _match(n, DENY)}


def settled(folder, now=None, settle=CKPT_SETTLE_S):
    now = now or time.time(); fs = [os.path.join(folder, n) for n in os.listdir(folder) if os.path.isfile(os.path.join(folder, n))]
    return bool(fs) and any(f.endswith(".safetensors") for f in fs) and all(now - os.path.getmtime(f) > settle for f in fs)


def path_leaks(text): return re.findall(r"(?:/home/|/mnt/|/Users/|@[A-Za-z0-9-]+\.[a-z]{2,})[^\"\s]*", text)


def ckpts_stage(stage, dir_name, repo_id, root, exclude_steps=(), prefix="", public=False, dry=False, api=None, retries=5, sleep=time.sleep, scrub=scrub_ok, base_model=BASE_MODEL, base_rev=BASE_REV, parent="", settle=CKPT_SETTLE_S, now=None, only_steps=(), include_final=False):
    """ upload EVERY settled weights checkpoint dir (intermediates; the final goes to the stage repo) of root/W/stages/<dir_name>/ckpt, except exclude_steps, to repo_id under <prefix>ckpt/step-NNNN/.
    Skips files already in the repo with the same size + sha256 (so it can run in a loop). Verifies size + LFS sha256. Writes MANIFEST.json (step, files with size + sha256, parent, config hash) and a model card.
    Visibility is set ONLY at repo creation (public flag); an existing repo keeps its visibility. -> result dict."""
    sd = os.path.join(root, "W", "stages", dir_name); res = {"stage": stage, "dir": dir_name, "repo": repo_id, "public": bool(public), "ok": False, "uploaded_steps": [], "skipped_unsettled": [], "problems": []}
    final, inter = plan(sd); todo = []
    if (include_final or not os.path.exists(os.path.join(sd, "FINAL_PATH"))) and final and os.path.isdir(final): inter = inter + [final]   # no FINAL_PATH = stage not finished (or the old partial run): its newest checkpoint is an ordinary one   # stages without a FINAL_PATH (the old partial T4): its newest checkpoint is an ordinary checkpoint
    for d in inter:
        st = ckpt_step(d)
        if st in set(exclude_steps) or (only_steps and st not in set(only_steps)): continue
        (todo if settled(d, now, settle) else res["skipped_unsettled"]).append(d)
    res["skipped_unsettled"] = [os.path.basename(d) for d in res["skipped_unsettled"]]
    expected, bad_cfg = {}, []
    for d in todo:
        for n, pth in ckpt_files(d).items():
            if n.endswith(".json") or n.endswith(".jinja"):
                leaks = path_leaks(open(pth, errors="ignore").read())
                if leaks: bad_cfg.append(f"{n} in {os.path.basename(d)}: {leaks[:2]}"); continue
            expected[f"{prefix}ckpt/step-{ckpt_step(d):04d}/{n}"] = pth
    res["files"] = {k: os.path.getsize(v) for k, v in expected.items()}; res["withheld_config_files"] = bad_cfg
    cfg_src = os.path.join(sd, "config.yaml"); cfg_sha = sha256_file(cfg_src) if os.path.exists(cfg_src) else None
    if dry: res.update(ok=True, dry_run=True, would_upload=sorted(res["files"]), bytes=sum(res["files"].values())); return res
    if not todo: res["ok"] = True; return res
    api = api or get_api()
    try:
        retry(lambda: api.create_repo(repo_id, private=not public, exist_ok=True, repo_type="model"), retries, sleep, "create_repo")
        have = remote_index(api, repo_id)
    except Exception as e: res["problems"].append(f"repo access failed: {type(e).__name__}: {str(e)[:200]}"); return res
    manifest = {"repo": repo_id.split("/")[-1], "stage": stage, "base_model": base_model, "base_revision": base_rev, "parent": parent, "config_yaml_sha256": cfg_sha, "checkpoints": {}, "note": "research checkpoints, weights only"}
    old = {}
    try:
        if "MANIFEST.json" in have:
            from huggingface_hub import hf_hub_download
            old = json.load(open(hf_hub_download(repo_id, "MANIFEST.json", token=getattr(api, "token", None)))).get("checkpoints", {})
    except Exception: old = {}
    manifest["checkpoints"].update(old)
    try:
        for d in todo:
            st = ckpt_step(d); sub = f"{prefix}ckpt/step-{st:04d}"
            mine = {k: v for k, v in expected.items() if k.startswith(sub + "/")}
            need = [k for k, v in mine.items() if k not in have or have[k][0] != os.path.getsize(v)]
            if need:
                retry(lambda d=d, sub=sub: api.upload_folder(folder_path=d, path_in_repo=sub, repo_id=repo_id, allow_patterns=CKPT_ALLOW, ignore_patterns=DENY, commit_message=f"{stage}: step {st}"), retries, sleep, f"upload step {st}")
            ok, bad = verify(api, repo_id, mine); res["problems"] += bad
            if ok:
                idx = remote_index(api, repo_id); res["uploaded_steps"].append(st)
                manifest["checkpoints"][f"{prefix}step-{st:04d}"] = {"step": st, "path": sub, "files": {k.split("/")[-1]: {"size": idx[k][0], "sha256": idx[k][1]} for k in mine if k in idx}}
        with tempfile.TemporaryDirectory() as t:
            mp = os.path.join(t, "MANIFEST.json"); json.dump(manifest, open(mp, "w"), indent=1)
            card = os.path.join(t, "README.md")
            open(card, "w").write(ckpts_card(stage, repo_id, base_model, base_rev, parent))
            clean, why = scrub([card, mp])
            if not clean: res["problems"].append("scrub flagged README/MANIFEST, not uploaded: " + why.replace("\n", " ")[:200]); return res
            for n, pth in (("MANIFEST.json", mp), ("README.md", card)):
                retry(lambda n=n, pth=pth: api.upload_file(path_or_fileobj=pth, path_in_repo=n, repo_id=repo_id, commit_message=f"{stage}: {n}"), retries, sleep, f"upload {n}")
    except Exception as e: res["problems"].append(f"upload failed: {type(e).__name__}: {str(e)[:300]}"); return res
    res["ok"] = not res["problems"]; return res


def ckpts_card(stage, repo, base_model, base_rev, parent):
    return f"""---
license: apache-2.0
base_model: {base_model}
tags: [halo, crater, research-checkpoint]
---
# {repo.split('/')[-1]}

Research checkpoints (weights only) of stage `{stage}` of a small Halo-competition lineage, on top of Ministral 3 3B Base 2512 (`{base_model}`, revision `{base_rev}`). {parent}
Recipe in one paragraph: the student starts from the base model and is trained on a turn-based artillery game (Crater) with a plain-completion prompt; SFT stages imitate teacher moves, self-play stages use Halo's environmental GRPO with a payoff reward, and one control stage trains against a random reward. Each `ckpt/step-NNNN/` folder is one saved optimizer step; `MANIFEST.json` lists every file with size and sha256 and the parent. These are research checkpoints, not tuned for general use. No optimizer state, logs, data or evaluation items are published. Licence: Apache 2.0 (as the base model).
"""


def proof(stage, stage_dir, repo_id, pull_dest, api=None, **kw):
    """ UPLOAD PROOF: upload the checkpoint to a PRIVATE TEST repo (never public), verify it, then download it again into pull_dest and verify the pulled copy against the repo
    (size + LFS sha256) AND against the local Volume files. Result carries upload_mb_s. The test repo is left in place (private); deleting it is the author's call."""
    kw.setdefault("curve_steps", [])   # proof = final weights only)
    r = upload_stage(stage, stage_dir, repo_id, public=False, prune=False, api=api, **kw); r["proof"] = {"pulled": False}
    if not r["ok"]: return r
    api = api or get_api(); t0 = time.time()
    try:
        retry(lambda: api.snapshot_download(repo_id=repo_id, local_dir=pull_dest, repo_type="model"), 3, kw.get("sleep", time.sleep), "snapshot_download")
    except Exception as e:
        r["ok"] = False; r["problems"].append(f"pull failed: {type(e).__name__}: {str(e)[:200]}"); return r
    exp = {rp: os.path.join(pull_dest, rp) for rp in r["files"] if os.path.exists(os.path.join(pull_dest, rp))}
    ok, bad = verify(api, repo_id, exp)
    final, _ = plan(os.path.abspath(stage_dir)); loc = [n for n in r["files"] if "/" not in n and n.endswith(".safetensors")]
    same = all(os.path.exists(os.path.join(pull_dest, n)) and sha256_file(os.path.join(pull_dest, n)) == sha256_file(os.path.join(final, n)) for n in loc)
    r["proof"] = {"pulled": True, "pull_s": round(time.time() - t0, 1), "pulled_files": len(exp), "pull_matches_repo": ok, "pull_equals_volume_weights": same, "pull_dest": pull_dest}
    r["problems"] += bad; r["ok"] = bool(ok and same and len(exp) == len(r["files"]))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    u = sp.add_parser("upload"); u.add_argument("--stage", required=True); u.add_argument("--stage-dir", required=True); u.add_argument("--owner", default=os.environ.get("CRATER_HF_OWNER")); u.add_argument("--repo-id")
    u.add_argument("--public", action="store_true"); u.add_argument("--prune", choices=["yes", "no"], default="no"); u.add_argument("--dry-run", action="store_true"); u.add_argument("--retries", type=int, default=5)
    q = sp.add_parser("proof"); q.add_argument("--stage", required=True); q.add_argument("--stage-dir", required=True); q.add_argument("--owner", default=os.environ.get("CRATER_HF_OWNER")); q.add_argument("--repo-id"); q.add_argument("--pull-dest", required=True)
    c = sp.add_parser("ckpts"); c.add_argument("--stage", required=True); c.add_argument("--dir-name", required=True); c.add_argument("--repo-id", required=True); c.add_argument("--root", required=True); c.add_argument("--exclude-steps", default=""); c.add_argument("--prefix", default="")
    c.add_argument("--public", action="store_true"); c.add_argument("--dry-run", action="store_true"); c.add_argument("--parent", default=""); c.add_argument("--only-steps", default=""); c.add_argument("--include-final", action="store_true")
    v = sp.add_parser("verify-dir"); v.add_argument("--repo-id", required=True); v.add_argument("--revision", default="main"); v.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "ckpts":
        r = ckpts_stage(a.stage, a.dir_name, a.repo_id, a.root, [int(x) for x in a.exclude_steps.split(",") if x], a.prefix, a.public, a.dry_run, parent=a.parent, only_steps=[int(x) for x in a.only_steps.split(",") if x], include_final=a.include_final); print(json.dumps(r, indent=1)); return 0 if r["ok"] else 1
    if a.cmd == "verify-dir":
        api = get_api(); idx = remote_index(api, a.repo_id, a.revision); bad = []
        for rp, (size, sha) in idx.items():
            lp = os.path.join(a.dest, rp)
            if not os.path.isfile(lp): bad.append(f"missing locally: {rp}"); continue
            if os.path.getsize(lp) != size: bad.append(f"size differs: {rp}")
            elif sha and sha256_file(lp) != sha: bad.append(f"sha256 differs: {rp}")
        print(json.dumps({"repo": a.repo_id, "revision": a.revision, "files": len(idx), "problems": bad}, indent=1)); return 1 if bad or not idx else 0
    if a.cmd == "proof":
        owner = a.owner
        if not owner and not a.repo_id:   # Modal session 1: no --owner given -> the token's own user (docs promise this)
            try: owner = get_api().whoami().get("name") or ""
            except Exception as e: print("whoami failed:", type(e).__name__, str(e)[:120], file=sys.stderr)
        repo = a.repo_id or (f"{owner}/crater-upload-test" if owner else None)
        if not repo: print("need --owner (or env CRATER_HF_OWNER) or --repo-id", file=sys.stderr); return 2
        r = proof(a.stage, a.stage_dir, repo, a.pull_dest); print(json.dumps(r, indent=1)); json.dump(r, open(os.path.join(a.stage_dir, "upload_proof.json"), "w"), indent=1)
        print(f"UPLOAD_PROOF {'OK' if r['ok'] else 'FAILED'} upload_mb_s={r.get('upload_mb_s')} (repo {repo} stays PRIVATE)", flush=True); return 0 if r["ok"] else 1
    owner = a.owner
    if not owner and not a.repo_id and a.stage in REPO_NAMES:   # fix: the real T2 upload died with rc 2 (no owner); same fallback as `proof`: the token's own user
        try: owner = get_api().whoami().get("name") or ""
        except Exception as e: print("whoami failed:", type(e).__name__, str(e)[:120], file=sys.stderr)
    repo = a.repo_id or (f"{owner}/{REPO_NAMES[a.stage]}" if owner and a.stage in REPO_NAMES else None)
    if not repo: print("need --owner (or env CRATER_HF_OWNER) and a known stage, or --repo-id", file=sys.stderr); return 2
    r = upload_stage(a.stage, a.stage_dir, repo, a.public, a.prune == "yes", a.dry_run, retries=a.retries)
    json.dump(r, open(os.path.join(a.stage_dir, "hf_upload.json"), "w"), indent=1) if os.path.isdir(a.stage_dir) else None
    print(json.dumps(r, indent=1))
    if not r["ok"]: print(f"WARNING: weights of {a.stage} only on the Volume (HF upload not verified): " + "; ".join(r["problems"])[:400], file=sys.stderr); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
