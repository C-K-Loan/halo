"""LOCKED-prompt renderer of the NEW lineage. NEW FILE. ONE place that makes the prompt text for teacher data, SFT rows, eval and self-play.
  prompt = <lock file head, byte for byte, up to and including 'Observation:\\n'> + <observation built by render_observation()> ; reply wrapper = reply_wrapper() (\\n\\nReply:\\n).
The head NEVER comes from crater15/wording.py or a template; only the observation is rendered here (bazooka only: no AMMO line, no fuse text).
Observation order: ROUND line | WORMS | OBJECTS | GROUND HEIGHT table | [history: PREVIOUS ROUND / LAST 2 ROUNDS] | 'Your move for ..' | closing instruction.
The lock path is a parameter everywhere (default crater_p2/PROMPT_LOCK.txt, created once by `python3 tools/prompt_lock.py freeze <file>`); the stand-in is crater_p2/PROMPT_LOCK.candidate.txt."""
from __future__ import annotations
import hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from crater import sim
from crater15 import par_sim as P, prompt as Pr, wording as W, base_wrapper as BW

DEFAULT_LOCK = os.path.join(HERE, "PROMPT_LOCK.txt")
CANDIDATE_LOCK = os.path.join(HERE, "PROMPT_LOCK.candidate.txt")
MARK = "Observation:\n"
CAP = 15
GRAMMAR_META = {"grammar": "compact"}      # what crater15 template meta carries (parser grammar)


def sha_path(lock_path: str) -> str:
    """PROMPT_LOCK.txt -> PROMPT_LOCK.sha256 ; PROMPT_LOCK.candidate.txt -> PROMPT_LOCK.candidate.sha256"""
    return lock_path[:-4] + ".sha256" if lock_path.endswith(".txt") else lock_path + ".sha256"


def sha256_file(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def lock_info(lock_path: str | None = None) -> dict:
    """Provenance fields for every stage's manifest: {'prompt_lock_path', 'prompt_lock_sha256', 'prompt_wrapper'}."""
    lp = os.path.abspath(lock_path or DEFAULT_LOCK)
    return {"prompt_lock_path": os.path.relpath(lp, ROOT), "prompt_lock_sha256": sha256_file(lp), "prompt_wrapper": BW.SEP}


_HEADS: dict = {}
def load_head(lock_path: str | None = None) -> str:
    """Lock file text up to and including 'Observation:\\n' (the static part of every prompt)."""
    lp = os.path.abspath(lock_path or DEFAULT_LOCK)
    raw = open(lp, "rb").read()
    if raw not in _HEADS:
        t = raw.decode("utf-8")
        if t.count(MARK) != 1: raise ValueError(f"{lp}: expected exactly one 'Observation:' line, found {t.count(MARK)}")
        _HEADS[raw] = t[:t.index(MARK) + len(MARK)]
    return _HEADS[raw]


# ---- the ONE observation renderer ---------------------------------------------------------------------------------------------------
def _cols(xs): return " ".join(f"x={x}" for x in sorted(xs)) or "none"


def observation_sections(game, seat: int) -> list:
    """-> [(name, text)] in the fixed order ROUND, WORMS, OBJECTS, GROUND, [HISTORY], MOVE, INSTRUCTION. `game` = par_sim.Game at the start of a round."""
    s = game.s; r = P.round_of(s); wind = P.wind_of(s.seed, r); me = s.worms[seat]
    blow = "calm" if wind == 0 else f"blows {'right' if wind > 0 else 'left'}"
    wl = []
    for o in s.worms:
        tag = "yours" if o.team == seat else "enemy"
        wl.append(f"{o.id} ({tag}) x={o.x} ground={s.heights[o.x]} hp={o.hp}" if o.alive else f"{o.id} dead")
    h = s.heights
    ground = [f"GROUND HEIGHT for columns 0 to {sim.W - 1}, ten per line:"] + [f"{i:>3}: " + " ".join(f"{v:>2}" for v in h[i:i + 10]) for i in range(0, sim.W, 10)]
    sec = [("ROUND", W.ROUND_LINE.format(round=r + 1, cap=game.cap, team=sim.TEAM_NAMES[seat], worm=me.id, wind=f"{wind:+d}".replace("+0", "0"), blow=blow)),
           ("WORMS", "WORMS\n" + "\n".join(wl)),
           ("OBJECTS", f"OBJECTS\nmines: {_cols(s.mines)}\ncrates: {_cols(s.crates)}"),
           ("GROUND", "\n".join(ground))]
    hist = Pr.history_text(game.rounds, seat, game.cap)
    if hist: sec.append(("HISTORY", hist))
    sec += [("MOVE", W.YOUR_MOVE.format(worm=me.id)), ("INSTRUCTION", W.INSTRUCTION)]
    return sec


def render_observation(game, seat: int) -> str:
    return "\n\n".join(t for _, t in observation_sections(game, seat))


def render_prompt(game, seat: int, lock_path: str | None = None) -> str:
    """Prompt text (NOT yet wrapped): lock head + observation. Round cap must be 15."""
    if game.cap != CAP: raise ValueError(f"locked lineage plays exactly {CAP} rounds, game.cap={game.cap}")
    return load_head(lock_path) + render_observation(game, seat)


def build_prompt(game, seat: int, template=None, lock_path: str | None = None):
    """Drop-in for crater15.prompt.build_prompt / crater_p2.prompt.build_prompt: (text, meta). `template` is ignored (the head is the lock file)."""
    return render_prompt(game, seat, lock_path), dict(GRAMMAR_META)


# ---- reply wrapper + SFT row: the ONLY places that add the separator / build a row -------------------------------------------------
def reply_wrapper(prompt_text: str) -> str:
    """Text a base model is given at self-play / eval time (prompt + '\\n\\nReply:\\n'); SFT sees the same through the chat template (crater15.base_wrapper)."""
    return BW.build_prompt_text(prompt_text)


def sft_text(prompt_text: str, reply_text: str):
    """(full text, loss spans) of one SFT sample: reply_wrapper(prompt) + reply + EOS."""
    return BW.build_sft_sample(prompt_text, reply_text)


def sft_row(prompt_text: str, reply_text: str, meta: dict, lock_path: str | None = None) -> dict:
    """One sft_p2b.jsonl row: {messages:[user,assistant], meta}; the lock sha256 goes into meta. The user content is the UNWRAPPED prompt (the chat template appends the separator)."""
    sft_text(prompt_text, reply_text)          # validates the reply (non-empty, no EOS / separator inside)
    m = dict(meta); m["prompt_lock_sha256"] = lock_info(lock_path)["prompt_lock_sha256"]
    return {"messages": [{"role": "user", "content": prompt_text}, {"role": "assistant", "content": reply_text}], "meta": m}
