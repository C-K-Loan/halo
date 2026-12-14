"""Graders for the near-transfer items of the Crater Eval set (items_C.jsonl). Pure python except `rg_score`, which needs the pinned `reasoning-gym` package.
  grader "rg_score"  Reasoning Gym task: only the content of the last \\boxed{} counts (SPIRAL rule, as every other part); that string (light LaTeX clean-up,
                     see clean_rg) is handed to the task's own `score_answer(answer, entry)` (EXCEPT game_of_life_halting: the library verifier accepts any non-empty answer, so we compare True/False ourselves); ONLY a score of exactly 1.0 counts as correct (no partial credit).
  grader "mcq_boxed" SpatialEval (text) and ACPBench MCQ: the boxed letter equals the gold letter (transfer_v3/mathcheck.choice, same as MMLU-Pro).
Interface as the other graders: score(item, reply) -> 0.0 / 1.0.  A reply without a box scores 0.0."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "transfer_v3")); sys.path.insert(0, os.path.join(HERE, ".."))
import mathcheck, graders
_DS = {}

def clean_rg(b):
    """Boxed content -> answer string for the Reasoning Gym verifier. Only unwraps formatting (\\text, $, LaTeX row breaks); never changes digits or letters."""
    t = b.strip()
    t = re.sub(r"\\(?:text|texttt|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\begin\{(?:p|b|v)?matrix\}|\\end\{(?:p|b|v)?matrix\}|\\begin\{array\}\{[^}]*\}|\\end\{array\}", "", t)
    t = t.replace("\\\\", "\n").replace("\\,", " ").replace("\\ ", " ").replace("\\;", " ")
    t = re.sub(r"\s*&\s*", " ", t)
    t = t.replace("$", "")
    return "\n".join(l.strip() for l in t.strip().split("\n"))

def _dataset(task, config):
    key = (task, json.dumps(config, sort_keys=True))
    if key not in _DS:
        try: import reasoning_gym as rg
        except ImportError: raise SystemExit("grader rg_score needs the pinned package: pip install reasoning-gym==0.1.25 (client venv)")
        _DS[key] = rg.create_dataset(task, size=1, seed=0, **config)
    return _DS[key]

def score_rg(item, reply):
    b = graders.last_boxed(reply) if isinstance(reply, str) else None
    if b is None: return 0.0
    m = item["meta"]
    if m["task"] == "game_of_life_halting":     # library bug (0.1.25): its verifier is bool(answer) == bool("False") -> ANY non-empty answer scores 1.0. We compare the True/False word ourselves.
        return float(clean_rg(b).strip().lower() == str(m["entry"]["answer"]).strip().lower())
    try: s = _dataset(m["task"], m["config"]).score_answer(clean_rg(b), m["entry"])
    except Exception: return 0.0
    return 1.0 if s == 1.0 else 0.0

def score(item, reply):
    if item["grader"] == "rg_score": return score_rg(item, reply)
    if item["grader"] == "mcq_boxed": return float(mathcheck.choice(reply, item["answer"]))
    raise KeyError(item["grader"])
