""". Run: python3 crater15/tests/test_base_wrapper.py. The three call sites (SFT row, self-play prompt, evaluation prompt) give ONE prompt string,
and the SFT loss mask excludes the prompt. Self-play and evaluation use the REAL prompt builder (crater15.prompt.build_prompt); SFT uses the real
dataset_export row layout (messages[0]=user prompt, messages[1]=assistant reply) and the 51 kept rows of wave 1 when present."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from crater15 import base_wrapper as BW, par_sim as P, prompt as Pr

HERE = os.path.dirname(os.path.abspath(__file__))


# ---- thin adapters: the intended call sites -------------------------------------------------------------------------------------------
def sft_entry(row):                       # call site: crater15/dataset_export.py:33 row -> Halo SFT text row
    return BW.build_sft_sample(row["messages"][0]["content"], row["messages"][1]["content"])


def selfplay_entry(game, seat):           # call site: crater15/selfplay.py:125/222 (Pr.build_prompt) -> student rollout prompt
    return BW.build_prompt_text(Pr.build_prompt(game, seat, Pr.DEFAULT_TEMPLATE)[0])


def eval_entry(game, seat):               # call site: the future Crater 1.5 game evaluation (not built); same builder, same wrapper
    text, _meta = Pr.build_prompt(game, seat, Pr.DEFAULT_TEMPLATE)
    return BW.build_prompt_text(text)


def test_three_entries_identical_prompt():
    g = P.Game(500001, cap=P.CAP_ROUNDS)
    for seat in (0, 1):
        raw = Pr.build_prompt(g, seat, Pr.DEFAULT_TEMPLATE)[0]
        reply = "Reasoning line.\n\n### Final Answer:\n\\boxed{walk 2 shot 45 60}  \n"        # trailing spaces and newline must survive
        row = {"messages": [{"role": "user", "content": raw}, {"role": "assistant", "content": reply}]}
        text, spans = sft_entry(row)
        sp, ev = selfplay_entry(g, seat), eval_entry(g, seat)
        assert sp == ev == BW.build_prompt_text(raw)
        a = spans[0][0]
        assert text[:a] == sp, "SFT prompt part differs from the self-play prompt"
        assert text[a:] == reply + BW.EOS_TEXT
        assert sp.endswith(BW.SEP) and raw in sp


def test_loss_mask_excludes_prompt():
    g = P.Game(500001, cap=P.CAP_ROUNDS)
    raw = Pr.build_prompt(g, 0, Pr.DEFAULT_TEMPLATE)[0]; reply = "Move.\n\\boxed{shot 45 60}"
    text, spans = BW.build_sft_sample(raw, reply); m = BW.loss_mask(text, spans)
    n_prompt = len(BW.build_prompt_text(raw))
    assert sum(m[:n_prompt]) == 0, "prompt or separator has loss"
    assert all(m[n_prompt:]) and len(m) - n_prompt == len(reply) + len(BW.EOS_TEXT)
    assert text.endswith(BW.EOS_TEXT) and spans == [(n_prompt, len(text))]


def test_real_wave1_rows():
    f = os.path.join(HERE, "..", "runs_wave1", "kept.jsonl")
    if not os.path.exists(f): return
    n = 0
    for l in open(f):
        r = json.loads(l); row = {"messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["response"]}]}
        text, spans = sft_entry(row)
        assert text == r["prompt"] + BW.SEP + r["response"] + BW.EOS_TEXT and text[:spans[0][0]] == BW.build_prompt_text(r["prompt"])
        assert BW.reply_is_clean(r["response"]), (r["game"], r["round"]); n += 1
    assert n == 51, n


def test_refusals_and_stop_rule():
    for bad in ("", "x</s>y", "a" + BW.SEP + "b"):
        try: BW.build_sft_sample("p", bad); raise AssertionError("accepted " + repr(bad))
        except ValueError: pass
    assert BW.finish_ok("stop") and not BW.finish_ok("length") and BW.STOP_STRINGS == ()


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"): v(); print("ok", k)
