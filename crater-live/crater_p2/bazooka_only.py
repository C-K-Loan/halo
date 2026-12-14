"""BAZOOKA-ONLY setting for the new lineage. NEW FILE; nothing existing is edited. Use as a context manager around a game / data-generation / eval process:
    with bazooka_only(): ... P.Game(...), Pr.build_prompt(...), parse.parse_reply(...), policies.choose(...)
What it changes (all restored on exit):
  1. par_sim.ALLOWED and policies.ALLOWED = ("bazooka",): parse._check rejects every other weapon ('weapon ... is not in play'), the bot cannot pick a grenade (policies.fallback / best_action allowed=), prompt.state_parts lists only bazooka.
  2. sim.WEAPONS["grenade"]["ammo"] = 0 for games created inside the context: state.ammo grenade = 0, so the naive/robust bot (policies: `ammo.get("grenade", 0) > 0`) never builds grenade candidates, and a grenade is also 'none left' for the engine.
  3. wording.STATE_BLOCK without the 'AMMO ...' line (no AMMO line in the observation).
History lines (wording.ACT_SHOT*, prompt._step_acts) print the weapon and ' fuse N' only for the shot actually fired: with 1 + 2 nobody fires a grenade, so they never mention one. The STATIC rules text is NOT changed here: use results/prompts/aim-prompt-v5-bazooka-only.txt as the head (tools/game_score_p3p4.py splice), see results/bazooka_only_plan.md.
The grenade parse reason ('a grenade needs fuse=<1..5>' when fuse is missing, else 'not in play') is only a log string: any grenade in the box is an invalid move, like any other unknown weapon."""
from __future__ import annotations
import contextlib, os, sys
C = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if C not in sys.path: sys.path.insert(0, C)
from crater import sim
from crater15 import par_sim as PS, policies as POL, wording as W

AMMO_BLOCK = "AMMO {AMMO}\n\n"

@contextlib.contextmanager
def bazooka_only():
    saved = (PS.ALLOWED, POL.ALLOWED, sim.WEAPONS["grenade"]["ammo"], W.STATE_BLOCK)
    if AMMO_BLOCK not in W.STATE_BLOCK: raise RuntimeError("STATE_BLOCK has no 'AMMO {AMMO}' paragraph (changed upstream?)")
    PS.ALLOWED = POL.ALLOWED = ("bazooka",); sim.WEAPONS["grenade"]["ammo"] = 0; W.STATE_BLOCK = W.STATE_BLOCK.replace(AMMO_BLOCK, "", 1)
    try: yield
    finally: PS.ALLOWED, POL.ALLOWED, sim.WEAPONS["grenade"]["ammo"], W.STATE_BLOCK = saved
