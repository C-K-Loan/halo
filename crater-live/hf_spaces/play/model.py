"""The opponent: our released checkpoint (CKL/Ministral-3B-Armageddon-0.1, ckpt/step-0120, base Ministral-3-3B-Base-2512), prompted exactly as the eval harness
does: raw text completion = P1 prompt + base_wrapper.SEP ("\\n\\nReply:\\n"), one BOS from the tokenizer, sampling T=0.6 top_p=0.95, stop on EOS.
CRATER_FAKE_MODEL=1 swaps in a stub that returns random valid boxed moves (local tests, no GPU, no download)."""
import os, random, re, time

BASE_REPO, BASE_REV = "mistralai/Ministral-3-3B-Base-2512", "6f9c4b12a95b139af68670a6713616b757923735"
CKPT_REPO, CKPT_SUB = os.environ.get("CRATER_CKPT_REPO", "CKL/Ministral-3B-Armageddon-0.1"), os.environ.get("CRATER_CKPT_SUB", "ckpt/step-0120")
MAX_NEW = int(os.environ.get("CRATER_MAX_NEW_TOKENS", "1500"))
TEMP, TOP_P = 0.6, 0.95
FAKE = os.environ.get("CRATER_FAKE_MODEL") == "1"


class FakeModel:
    name = "fake stub (random valid moves)"
    def generate(self, prompt_text, seed):
        rng = random.Random(seed); t0 = time.time()
        ang = rng.randint(20, 80) if rng.random() < .5 else rng.randint(100, 160)
        mv = f"walk={rng.choice([-6, -3, 3, 6])} " if rng.random() < .5 else ""
        text = f"(stub) I will aim at the enemy.\n\\boxed{{{mv}bazooka angle={ang} power={rng.randint(35, 95)}}}"
        return {"text": text, "finish": "stop", "tokens_out": len(text.split()), "seconds": time.time() - t0}


def load_hf():
    """Module-level load for ZeroGPU: weights go to 'cuda' (intercepted by `spaces`), tokenizer from the checkpoint folder (base repo as fallback)."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    path = snapshot_download(CKPT_REPO, allow_patterns=[CKPT_SUB + "/*"])
    wdir = os.path.join(path, CKPT_SUB)
    try: tok = AutoTokenizer.from_pretrained(wdir)                       # the folder holds tokenizer.json + tokenizer_config.json (checked: 1 BOS, SEP encodes)
    except Exception: tok = AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REV)
    model = _load_causal_lm(wdir, torch).to("cuda").eval()
    return tok, model


def _load_causal_lm(wdir, torch):
    import json
    cfg = json.load(open(os.path.join(wdir, "config.json")))
    arch = (cfg.get("architectures") or [""])[0]
    import transformers
    # Ministral 3 ships as a multimodal Mistral3ForConditionalGeneration; text-only generation works through it. If the checkpoint was exported
    # text-only (Ministral3ForCausalLM / MistralForCausalLM) AutoModelForCausalLM handles it. Resolve by the architecture named in config.json.
    cls = getattr(transformers, arch, None) or transformers.AutoModelForCausalLM
    return cls.from_pretrained(wdir, dtype=torch.bfloat16)


class HFModel:
    name = f"{CKPT_REPO}@{CKPT_SUB}"
    def __init__(self, tok, model): self.tok, self.model = tok, model
    def generate(self, prompt_text, seed):
        import torch
        t0 = time.time()
        ids = self.tok(prompt_text, return_tensors="pt", add_special_tokens=True).to(self.model.device)   # exactly one BOS
        torch.manual_seed(seed)
        out = self.model.generate(**ids, max_new_tokens=MAX_NEW, do_sample=True, use_cache=True, temperature=TEMP, top_p=TOP_P, eos_token_id=self.tok.eos_token_id,
                                  pad_token_id=self.tok.eos_token_id)
        new = out[0, ids["input_ids"].shape[1]:]
        finish = "stop" if (len(new) and int(new[-1]) == self.tok.eos_token_id) else "length"
        text = self.tok.decode(new, skip_special_tokens=True)
        return {"text": text, "finish": finish, "tokens_out": int(len(new)), "seconds": time.time() - t0}
