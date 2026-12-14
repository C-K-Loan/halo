"""Thin shims so the EXISTING stage code renders through crater_p2.lockprompt without editing it. NEW FILE. Use as a context manager (restores on exit) or install()/uninstall().
  crater_p2.prompt.build_prompt  -> lockprompt.build_prompt   covers (a) tools/p2b_teacher_data.py (`P2.build_prompt(g, s, C.template())[0]`) and (d) crater_p2.core.P2SeatEpisode.prompt / halo_env (`P2P.build_prompt`):
                                                               both look the function up as a module attribute at call time.
  crater15.prompt.build_prompt   -> lockprompt.build_prompt   covers (c) the eval harness (tools/game_score/game_score.py calls Pr.build_prompt(game, seat, tpl)); NOT needed when the stage is started
                                                               with game_score_p3p4 `--prompt-file <lock>` inside bazooka_only() (that path is byte-identical already, tested).
  (b) the SFT row builder takes its user content from (a); lockprompt.sft_row is the single row constructor to switch to (see results/prompt_lock_plan.md).
The adapters also run the guard once per install (check_lock_file) and once per rendered prompt when check=True."""
from __future__ import annotations
import contextlib, os, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from crater15 import prompt as Pr15
from crater_p2 import prompt as Pr2, lockprompt as L, lockguard as G

_SAVED: list = []

def _make(lock_path, check):
    def build_prompt(game, seat, template=None):
        text, meta = L.build_prompt(game, seat, template, lock_path)
        if check: G.check_prompt(text, lock_path)
        return text, meta
    return build_prompt

def install(lock_path: str | None = None, check: bool = True, p2: bool = True, p15: bool = True):
    G.check_lock_file(lock_path or L.DEFAULT_LOCK)
    if _SAVED: raise RuntimeError("lock adapters already installed")
    fn = _make(lock_path, check)
    if p2: _SAVED.append((Pr2, Pr2.build_prompt)); Pr2.build_prompt = fn
    if p15: _SAVED.append((Pr15, Pr15.build_prompt)); Pr15.build_prompt = fn

def uninstall():
    while _SAVED: mod, orig = _SAVED.pop(); mod.build_prompt = orig

@contextlib.contextmanager
def locked(lock_path: str | None = None, check: bool = True, **kw):
    install(lock_path, check, **kw)
    try: yield
    finally: uninstall()
