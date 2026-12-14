"""ONE shared P2b prompt template for the new lineage (data generation, SFT, evaluation and crater_p2 import THIS module; P1 / crater15 stay untouched).
P2b prompt = the P1 prompt rendered by crater15.prompt.build_prompt (templates/P1.txt) with
  (1) its two-paragraph opening (GAME_LINE + INTRO) replaced by the ONE-line intro P2B_INTRO (results/prompts/aim-prompt-v2.txt, and
  (2) the aiming block (crater_p2/P2b_block.txt: 'FLIGHT PHYSICS ... No \\text, no braces.') inserted between the ANSWER section and 'Observation:'.
Source of truth for the static text: results/prompts/aim-prompt-v2.txt (tests/test_p2_env.py checks the rendered static part against that file byte for byte, cap 25)."""
from __future__ import annotations
import os
from crater15 import prompt as Pr, wording as W

P2B_INTRO = "You are playing Crater, a two-player artillery game. Players A and B have one worm each. Make valid moves to win."
MARK = "Observation:\n"
BLOCK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "P2b_block.txt")
_OLD_OPEN = W.GAME_LINE + "\n\n" + W.INTRO
_BLK: dict = {}


def block() -> str:
    if "b" not in _BLK:
        _BLK["b"] = open(BLOCK_PATH).read().rstrip("\n") + "\n"
    return _BLK["b"]


def to_p2b(p1_text: str) -> str:
    """P1 prompt text -> P2b prompt text (pure string transform; raises if the P1 text does not have the expected opening / exactly one 'Observation:')."""
    if not p1_text.startswith(_OLD_OPEN):
        raise ValueError("P1 prompt does not start with GAME_LINE + INTRO")
    if p1_text.count(MARK) != 1:
        raise ValueError(f"expected exactly one 'Observation:' in the prompt, found {p1_text.count(MARK)}")
    t = P2B_INTRO + p1_text[len(_OLD_OPEN):]
    return t.replace(MARK, block() + "\n" + MARK, 1)


def build_prompt(game, seat: int, template=Pr.DEFAULT_TEMPLATE):
    """Same signature/return as crater15.prompt.build_prompt: -> (P2b prompt text, meta). `template` = the P1 template (path or loaded tuple)."""
    text, meta = Pr.build_prompt(game, seat, template)
    return to_p2b(text), meta
