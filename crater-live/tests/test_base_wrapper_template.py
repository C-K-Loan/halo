"""CPU test: base_wrapper.CHAT_TEMPLATE_JINJA renders to exactly '<s>' + prompt + SEP (+ reply + '</s>'), with REAL newlines, and the file the RL serve
gets (tools/train_stage.sh pre-step -> --chat-template $RUN/base_chat_template.jinja) has no literal backslash-n. `python3 tests/test_base_wrapper_template.py`
Needs jinja2 (system python has none: re-runs itself with results/ministral3_base/.venv python; real tokenizer check only if a local tokenizer + transformers exist)."""
import glob, json, os, re, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.dont_write_bytecode = True
try:
    import jinja2
except ImportError:
    py = os.path.join(ROOT, "results", "ministral3_base", ".venv", "bin", "python")
    if os.environ.get("_BWT_REEXEC") or not os.path.exists(py): print("FAIL: no jinja2 and no venv python"); sys.exit(1)
    sys.exit(subprocess.call([py, os.path.abspath(__file__)], env=dict(os.environ, _BWT_REEXEC="1")))
from crater15 import base_wrapper as W


def _p1_prompt():
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "crater15_dataset", "run", "games", "*", "calls.jsonl"))):
        for l in open(f):
            d = json.loads(l)
            if d.get("kind") == "raw": return d["request"]["messages"][0]["content"]
    raise AssertionError("no stored P1 prompt in results/crater15_dataset/run/games/*/calls.jsonl")


def _render(tpl, msgs):
    env = jinja2.Environment(); return env.from_string(tpl).render(messages=msgs, bos_token=W.BOS_TEXT, eos_token=W.EOS_TEXT)


def _prestep_file_text():
    """Run the exact python pre-step block of tools/train_stage.sh (extracted from the script) and return the written file content."""
    sh = open(os.path.join(ROOT, "tools", "train_stage.sh")).read()
    m = re.search(r"python3 - \"\$CRATER\" \"\$RUN/base_chat_template\.jinja\" <<'PY'\n(.*?)\nPY\n", sh, re.S)
    assert m, "pre-step block not found in train_stage.sh"
    assert '--chat-template "$RUN/base_chat_template.jinja"' in sh, "vLLM serve no longer takes the pre-step file"
    with tempfile.TemporaryDirectory() as t:
        out = os.path.join(t, "base_chat_template.jinja")
        subprocess.check_call([sys.executable, "-c", m.group(1), ROOT, out])
        return open(out).read()


def test_sep_real_newlines():
    assert W.SEP == "\n\nReply:\n" and "\\" not in W.SEP


def test_single_turn():
    p = _p1_prompt()
    assert _render(W.CHAT_TEMPLATE_JINJA, [{"role": "user", "content": p}]) == "<s>" + p + "\n\nReply:\n" == "<s>" + W.build_prompt_text(p)


def test_sft_row():
    p, reply = _p1_prompt(), "x = 12\nFIRE angle 45 power 60"
    got = _render(W.CHAT_TEMPLATE_JINJA, [{"role": "user", "content": p}, {"role": "assistant", "content": reply}])
    assert got == "<s>" + p + "\n\nReply:\n" + reply + "</s>" == W.BOS_TEXT + W.build_sft_sample(p, reply)[0]


def test_serve_template_file_no_literal_backslash_n():
    t = _prestep_file_text()
    assert t == W.CHAT_TEMPLATE_JINJA and "\\n\\nReply" in t.replace("\n", "\\n")  # file written verbatim
    p = _p1_prompt()
    assert _render(t, [{"role": "user", "content": p}]) == "<s>" + p + "\n\nReply:\n"
    assert "\\n" not in _render(t, [{"role": "user", "content": "a"}]), "rendered text holds a literal backslash-n"


def test_real_tokenizer_if_available():
    import importlib.util
    if importlib.util.find_spec("transformers") is None:
        print("  (transformers absent: jinja2 only)"); return
    for k in [k for k in sys.modules if k.split(".")[0] == "mistral_common"]: del sys.modules[k]
    sys.modules["mistral_common"] = None          # hide it, as tools/check_sft_eos.py does: the MistralCommonBackend route ignores chat_template
    from transformers import AutoTokenizer
    cands = [d for d in glob.glob(os.path.join(ROOT, "results", "ministral3_base*")) + glob.glob(os.path.join(ROOT, "results", "ministral3_base", "*")) if os.path.isdir(d) and os.path.exists(os.path.join(d, "tokenizer.json"))]
    if not cands: print("  (no local tokenizer.json: jinja2 only)"); return
    tok = AutoTokenizer.from_pretrained(cands[0]); p = _p1_prompt()
    got = tok.apply_chat_template([{"role": "user", "content": p}], chat_template=W.CHAT_TEMPLATE_JINJA, tokenize=False)
    assert got == "<s>" + p + "\n\nReply:\n", repr(got[-40:])


if __name__ == "__main__":
    ok = bad = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            try: f(); ok += 1; print("PASS", n)
            except Exception as e: bad += 1; print("FAIL", n, repr(e)[:300])
    print(f"{ok} passed, {bad} failed"); sys.exit(1 if bad else 0)
