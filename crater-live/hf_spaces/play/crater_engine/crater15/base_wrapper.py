"""ONE plain-text wrapper for the Ministral 3 3B BASE model (no chat template exists for a Base model). Pure python, no model, no tokenizer.

Text format):
    <prompt text, verbatim, as crater15.prompt.build_prompt returns it> + SEP + <reply> + EOS
  SEP = "\\n\\nReply:\\n" is the only marker. The model continues after SEP with the reply and ends it with the EOS token.
  - BOS: NOT part of these strings. Exactly one BOS is added by the tokenizer / Halo (halo/data/chat_render.py strips a rendered BOS where the
    tokenizer's post-processor adds its own, so the jinja template below may start with the bos token without doubling it). Check once with the real tokenizer.
  - End of reply: the EOS token (EOS_TEXT "</s>") and nothing else. SFT trains the EOS token as the last loss token, self-play and evaluation
    stop on the model's EOS (vLLM default), with NO `stop` strings. A reply cut at max_tokens (finish_reason "length") is invalid, as in crater15/parse.py.
  - Loss: reply characters + EOS only; the prompt and SEP are masked.
  - The reply is stored verbatim (no strip, no shortening).
Every stage must build its prompt through build_prompt_text() and its SFT rows through build_sft_sample(); nothing else may concatenate the pieces."""
from __future__ import annotations

SEP = "\n\nReply:\n"
EOS_TEXT = "</s>"
BOS_TEXT = "<s>"
STOP_STRINGS: tuple = ()          # decided: no text stop strings anywhere; stopping = model EOS token
MAX_REPLY_TOKENS = 4096           # same cap as the teacher run (dataset_gen.py:81)

# The same text as a chat template for servers/trainers that only take messages (Halo SFT renders `messages` through a template; vLLM chat endpoint).
# FIX: SEP is emitted through a jinja string EXPRESSION ({{ '\\n\\nReply:\\n' }}); the old literal text outside any tag held a backslash + n pair, not a newline (and a `{%-` after it would eat a real trailing newline).
# assistant_message_template for Halo SFT = SEP (the span after it is the loss span). Not rendered in the test (no jinja2 installed here).
CHAT_TEMPLATE_JINJA = (
    "{{ bos_token }}{%- for m in messages -%}"
    "{%- if m['role'] == 'user' -%}{{ m['content'] }}{{ '" + SEP.replace("\n", "\\n") + "' }}{%- elif m['role'] == 'assistant' -%}{{ m['content'] }}{{ eos_token }}{%- endif -%}"
    "{%- endfor -%}"
)


def build_prompt_text(prompt_text: str) -> str:
    """Text the model is given at self-play time and at evaluation time, and the prompt part of every SFT sample."""
    if not isinstance(prompt_text, str) or not prompt_text:
        raise ValueError("prompt_text must be a non-empty string")
    if EOS_TEXT in prompt_text or BOS_TEXT in prompt_text:
        raise ValueError("prompt_text contains a special-token string")
    return prompt_text + SEP


def reply_is_clean(reply_text: str) -> bool:
    """A reply that is non-empty and holds neither EOS text nor a second SEP (a run-on into a new 'turn')."""
    return bool(reply_text) and EOS_TEXT not in reply_text and SEP not in reply_text


def build_sft_sample(prompt_text: str, reply_text: str):
    """-> (text, loss_spans). text = build_prompt_text(prompt) + reply + EOS; loss_spans = [(start, end)] character offsets into text
    (end exclusive) = reply and EOS. Everything before `start` (prompt and SEP) is masked."""
    if not reply_is_clean(reply_text):
        raise ValueError("reply is empty or contains EOS text / the separator")
    head = build_prompt_text(prompt_text)
    text = head + reply_text + EOS_TEXT
    return text, [(len(head), len(text))]


def loss_mask(text: str, spans) -> list:
    """Per-character 0/1 mask from the spans (the trainer's token mask is the same cut at the SEP / EOS token boundary)."""
    m = [0] * len(text)
    for a, b in spans:
        for i in range(a, b): m[i] = 1
    return m


def finish_ok(finish_reason: str) -> bool:
    """Stop rule for self-play and evaluation: only a natural stop (EOS) is a valid reply; 'length' = cut = invalid."""
    return finish_reason == "stop"
