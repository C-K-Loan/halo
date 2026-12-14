""" optional /v1/chat/completions mode for the reasoning-model reference row (E0r). Off unless CHAT_SYSTEM_FILE is set (then the base harness path is untouched).
The system prompt = the vendor's SYSTEM_PROMPT.txt as the model card sends it: text / thinking (closed) / text chunks. The user message = the task prompt WITHOUT the base wrapper separator.
Reasoning ON as the vendor intends: server --reasoning-parser mistral; the final answer = message.content (what is scored), the reasoning = message.reasoning(_content) is stored but not scored.
max_tokens (the 4,096 cap) counts reasoning + answer tokens together (vLLM max_tokens)."""
import os

def enabled(): return bool(os.environ.get("CHAT_SYSTEM_FILE"))

def system_message():
    s = open(os.environ["CHAT_SYSTEM_FILE"]).read(); b = s.find("[THINK]"); e = s.find("[/THINK]")
    return {"role": "system", "content": [{"type": "text", "text": s[:b]}, {"type": "thinking", "thinking": s[b + len("[THINK]"):e], "closed": True}, {"type": "text", "text": s[e + len("[/THINK]"):]}]}

def messages(user_text): return [system_message(), {"role": "user", "content": user_text}]

def choice_text(c):
    m = c.get("message") or {}; return (m.get("content") or ""), (m.get("reasoning") or m.get("reasoning_content") or "")
