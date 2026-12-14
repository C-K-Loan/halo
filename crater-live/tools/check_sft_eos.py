#!/usr/bin/env python3
""" EOS / mask / length check of the SFT export rows, run through Halo's OWN SFT code path (CPU, no model, no GPU, no network).

For every row of the given jsonl files ({"messages":[user, assistant], "meta":...}) it does what scripts/training/sft.py does:
  render  = halo.data.chat_render.tokenize_training_conversation(tokenizer with crater15.base_wrapper.CHAT_TEMPLATE_JINJA, messages, eos ids)
  mask    = halo.data.completion_spans.resolve_completion_spans(ids, tokenize(assistant_message_template), eos ids, PADDED_SPAN_POLICY, span_bounds)
  length  = rows with len(ids) > max_length are DROPPED by Halo (never truncated): counted here and a FAIL unless --allow-drop
and asserts (a) last token id == tokenizer.eos_token_id, exactly one EOS in the row, one BOS at the front; (b) exactly one loss span, it starts at the
assistant_message_template marker and ends on the EOS, every token before the marker is masked, the trained text (after the marker) decodes to the reply
verbatim, the prompt tokens decode to the prompt; (c) token-length distribution and the max vs max_length. Also probes the tokenizer route once:
'x</s>' must give the single EOS id 2 (the trap: mistral_common does not parse the string).
Halo modules are imported from halo-private by file with stub parents (no torch needed) when torch is missing; otherwise the real package.
Needs python with transformers + tokenizers + jinja2 (the venv results/ministral3_base/.venv has them). Exit 0 = pass, 1 = fail, 2 = cannot run.
  python3 tools/check_sft_eos.py [--data FILE ...] [--tokenizer-dir DIR] [--config results/configs/T2_sft.yaml] [--max-length N] [--limit N] [--json-out F] [--allow-drop]
Default data: results/crater15_dataset{,_alt}/sft_n1.jsonl when present, else sft.jsonl (and says so)."""
import sys, os, json, argparse, collections, importlib, statistics as st
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); CRATER = os.path.normpath(os.path.join(HERE, ".."))
HALO = os.path.normpath((lambda _p: _p if os.path.isdir(_p) else os.path.dirname(_p))(os.path.join(CRATER, "..", "halo-private")))
DEFAULT_TOK = os.path.join(CRATER, "results", "ministral3_base")
DEFAULT_CFG = os.path.join(CRATER, "results", "configs", "T2_sft.yaml")


def read_cfg(path):
    """Tiny reader for the two keys we need (no yaml import needed): max_length, assistant_message_template."""
    out = {}
    for ln in open(path):
        s = ln.split("#", 1)[0].rstrip()
        for key in ("max_length", "assistant_message_template"):
            if s.startswith(key + ":"):
                v = s.split(":", 1)[1].strip()
                out[key] = json.loads(v) if v.startswith('"') else (int(v) if v.isdigit() else v)
    return out


def load_halo(hide_mc=True):
    """-> (modules dict, 'real'|'stub'). Imports transformers BEFORE any torch stub (transformers inspects torch)."""
    import types
    if hide_mc: sys.modules["mistral_common"] = None   # the trainer image (uv.lock) does not install mistral_common: AutoTokenizer then loads TokenizersBackend (tokenizer.json), not MistralCommonBackend
    try:
        import transformers  # noqa: F401
    except Exception as e:
        raise SystemExit(f"cannot run: transformers/tokenizers missing ({e}); use results/ministral3_base/.venv/bin/python")
    try:
        import torch  # noqa: F401
        real = True
    except Exception:
        real = False
    if real:
        sys.path.insert(0, HALO)
        mode = "real"
    else:
        def pkg(name, path):
            m = types.ModuleType(name); m.__path__ = [path]; sys.modules[name] = m
        pkg("halo", HALO + "/halo"); pkg("halo.data", HALO + "/halo/data"); pkg("halo.runtime", HALO + "/halo/runtime")
        t = types.ModuleType("torch")
        class Tensor: pass
        t.Tensor = Tensor; sys.modules["torch"] = t
        pkg("halo.kernels", ""); k = types.ModuleType("halo.kernels.logprobs"); k.LABEL_IGNORE_INDEX = -100; sys.modules["halo.kernels.logprobs"] = k
        r = types.ModuleType("halo.runtime.ranks"); r.is_global_main_process = lambda: True; sys.modules["halo.runtime.ranks"] = r
        mode = "stub"
    m = {n: importlib.import_module("halo.data." + n) for n in ("chat_render", "completion_spans", "turn_markers")}
    return m, mode


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else None


def check_file(path, tok, H, marker, marker_ids, eos_ids, span_bounds, max_length, limit, bw):
    cr, cs = H["chat_render"], H["completion_spans"]
    eos_id = tok.eos_token_id; bos_id = tok.bos_token_id
    rep = collections.Counter(); fails = []; lens = []; per_kind = collections.defaultdict(list); trained_n = []; examples = {}
    kw = dict(conversation_field="messages", system_prompt=None, model_supports_system_role=True, interleaved_thinking=False,
              tools_field=None, reasoning_effort_field=None)

    def fail(i, why):
        rep["fail_" + why] += 1
        if len(fails) < 15: fails.append((i, why))

    for i, line in enumerate(open(path)):
        if limit and i >= limit: break
        if not line.strip(): continue
        row = json.loads(line); rep["rows"] += 1
        msgs = row["messages"]
        if [m["role"] for m in msgs] != ["user", "assistant"]: fail(i, "roles"); continue
        prompt, reply = msgs[0]["content"], msgs[1]["content"]
        if bw.EOS_TEXT in prompt or bw.EOS_TEXT in reply or bw.BOS_TEXT in reply: fail(i, "special_string_in_text")
        enc = cr.tokenize_training_conversation(tok, msgs, row, eos_ids, **kw)
        ids = list(enc["input_ids"]); n = len(ids); lens.append(n)
        per_kind[(row.get("meta") or {}).get("kind_id", "?")].append(n)
        if n > max_length: rep["over_max_length_dropped_by_halo"] += 1; fail(i, "over_max_length"); continue
        ok = True
        if ids[-1] != eos_id: fail(i, "last_not_eos"); ok = False
        if sum(1 for t in ids if t in eos_ids) != 1: fail(i, "eos_count_not_1"); ok = False
        if ids[0] != bos_id or ids.count(bos_id) != 1: fail(i, "bos_not_single_front"); ok = False
        starts, ends = cs.resolve_completion_spans(ids, marker_ids, eos_ids, span_bounds=span_bounds, **cs.PADDED_SPAN_POLICY)
        if len(starts) != 1 or ends[0] == -1: fail(i, "span_count_or_unclosed"); continue
        s, e = starts[0], ends[0]
        labels = cs.build_span_labels(ids, ids, (starts, ends))
        trained = [j for j, v in enumerate(labels) if v != -100]
        if trained != list(range(s, e + 1)): fail(i, "labels_not_one_block"); ok = False
        if e != n - 1: fail(i, "span_not_ending_at_last_token"); ok = False
        if ids[s:s + len(marker_ids)] != marker_ids: fail(i, "span_not_at_marker"); ok = False
        if any(labels[j] != -100 for j in range(s)): fail(i, "prompt_not_masked"); ok = False
        if sum(1 for j in range(n - len(marker_ids)) if ids[j:j + len(marker_ids)] == marker_ids) != 1: fail(i, "marker_not_unique"); ok = False
        rendered_ok = tok.decode(ids[s:e + 1], skip_special_tokens=False) == marker + reply + bw.EOS_TEXT   # the trained span = marker + reply + EOS text
        if not rendered_ok: fail(i, "trained_span_text_mismatch"); ok = False
        body = ids[s + len(marker_ids):e]
        if not body: fail(i, "empty_reply_tokens"); ok = False
        if labels[e] != eos_id: fail(i, "eos_not_trained"); ok = False
        if tok.decode(body, skip_special_tokens=False) != reply: fail(i, "reply_decode_mismatch"); ok = False
        head_txt = bw.build_prompt_text(prompt)
        if not head_txt.endswith(marker): fail(i, "marker_not_suffix_of_prompt_plus_sep"); ok = False
        elif tok.decode(ids[1:s], skip_special_tokens=False) != head_txt[:len(head_txt) - len(marker)]: fail(i, "prompt_decode_mismatch"); ok = False
        trained_n.append(len(trained))
        if ok: rep["ok"] += 1
        if "first" not in examples: examples["first"] = {"head": ids[:6], "around_marker": ids[s - 2:s + len(marker_ids) + 2], "tail": ids[-4:]}
    out = {"file": path, "rows": rep["rows"], "ok": rep["ok"], "fail_counts": {k: v for k, v in rep.items() if k.startswith("fail_")},
           "over_max_length_dropped_by_halo": rep["over_max_length_dropped_by_halo"], "first_failures": fails, "example_ids": examples.get("first"),
           "marker_tokens_trained": len(marker_ids), "trained_tokens_per_row_mean": round(st.mean(trained_n), 1) if trained_n else None}
    if lens:
        out["token_len"] = {"min": min(lens), "median": int(st.median(lens)), "mean": round(st.mean(lens), 1), "p90": pct(lens, 90), "p95": pct(lens, 95),
                            "p99": pct(lens, 99), "max": max(lens), "max_length": max_length, "over_6144": sum(1 for x in lens if x > 6144),
                            "over_max_length": sum(1 for x in lens if x > max_length), "total_tokens": sum(lens),
                            "headroom_max": max_length - max(lens)}
        out["token_len_by_kind"] = {k: {"n": len(v), "max": max(v), "p95": pct(v, 95)} for k, v in sorted(per_kind.items())}
    out["pass"] = rep["rows"] > 0 and not out["fail_counts"] and not rep["over_max_length_dropped_by_halo"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", action="append"); ap.add_argument("--tokenizer-dir", default=DEFAULT_TOK); ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--marker", help="override assistant_message_template (default: the config value)"); ap.add_argument("--max-length", type=int); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--json-out")
    ap.add_argument("--keep-mistral-common", action="store_true", help="do NOT hide mistral_common (shows the MistralCommonBackend route, expected to FAIL the probe)")
    ap.add_argument("--allow-drop", action="store_true", help="rows over max_length are only reported, not a FAIL")
    a = ap.parse_args()
    sys.path.insert(0, CRATER)
    from crater15 import base_wrapper as bw
    cfg = read_cfg(a.config); max_length = a.max_length or cfg.get("max_length", 8192)
    marker = a.marker if a.marker is not None else cfg.get("assistant_message_template", bw.SEP)
    data = a.data
    if not data:
        data = []
        for d in ("crater15_dataset", "crater15_dataset_alt"):
            p = os.path.join(CRATER, "results", d, "sft_n1.jsonl")
            if not os.path.exists(p): p = os.path.join(CRATER, "results", d, "sft.jsonl"); print(f"NOTE: sft_n1.jsonl missing for {d}, using sft.jsonl (pre-N1, pre-struck-map removal)")
            data.append(p)
    H, mode = load_halo(not a.keep_mistral_common)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir)
    tok.chat_template = bw.CHAT_TEMPLATE_JINJA
    eos_ids = H["turn_markers"].resolve_eos_token_ids(tok, None, None)
    marker_ids = H["turn_markers"].tokenize_response_template(marker, tok)
    probe = tok("x</s>", add_special_tokens=False)["input_ids"]
    route_ok = probe[-1] == tok.eos_token_id and probe.count(tok.eos_token_id) == 1
    if not route_ok:
        print("FAIL: tokenizer route does not parse '</s>' as the single EOS id:", probe, type(tok).__name__); return 1
    try:  # Halo's own construction-time probe (select_data_collator): short synthetic conversations, so it can PASS a marker that never matches the real rows
        H["completion_spans"].reject_untrainable_text_completions(tok, marker, eos_ids, H["completion_spans"].PADDED_SPAN_POLICY, "check_sft_eos")
        halo_preflight = "passes"
    except Exception as e:
        halo_preflight = f"REFUSES: {e}"
    span_bounds = H["completion_spans"].resolve_span_bounds(tok, marker, eos_ids)
    head = {"halo_import": mode, "tokenizer_class": type(tok).__name__, "tokenizer_dir": a.tokenizer_dir, "bos_id": tok.bos_token_id, "eos_id": tok.eos_token_id,
            "eos_ids": sorted(eos_ids), "marker": marker, "marker_ids": marker_ids, "span_bounds": repr(span_bounds), "max_length": max_length,
            "probe_x</s>": probe, "probe_single_eos_id": route_ok, "mistral_common_hidden": not a.keep_mistral_common, "chat_template": "crater15.base_wrapper.CHAT_TEMPLATE_JINJA",
            "halo_marker_preflight": halo_preflight, "policy": "PADDED_SPAN_POLICY (include_marker=True: the marker tokens ARE trained)"}
    print(json.dumps(head, indent=1))
    res = [check_file(p, tok, H, marker, marker_ids, eos_ids, span_bounds, max_length, a.limit, bw) for p in data]
    ok = route_ok
    for r in res:
        print(json.dumps(r, indent=1))
        ok &= r["pass"] or (a.allow_drop and not r["fail_counts"] and r["rows"] > 0)
    print("RESULT:", "PASS" if ok else "FAIL", "| rows", sum(r["rows"] for r in res), "| ok", sum(r["ok"] for r in res))
    if a.json_out:
        json.dump({"head": head, "files": res, "pass": bool(ok)}, open(a.json_out, "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
