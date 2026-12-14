"""Load crater/crater/spiral_env.py WITHOUT the Halo package (gpuhost has no Halo: the collection driver runs without the trainer).
Tries the real `halo` imports first; if they fail, installs minimal stand-ins in sys.modules for exactly the names spiral_env.py imports
(EnvironmentBase, episode keys, EpisodeGrade, Message/StepOutcome/Trajectory, ENGINE_CUT_FINISH_REASONS). Only the PURE parts of the env are used by the driver
(selfplay_map, _selfplay_state, _opponent_turns, parse_boxed_action, first_prompt, observe): the stubs carry no behaviour. `STUBBED` says which was used."""
from __future__ import annotations
import importlib, os, sys, types

CRATER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
STUBBED = False


def _mod(name, **attrs):
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m; return m


class _EnvironmentBase:
    DEFAULT_MAX_TURNS = 1
    def __init__(self, **kwargs): self.max_turns = kwargs.get("max_turns", self.DEFAULT_MAX_TURNS)
    def _truncate_observation(self, text): return text


def _install_stubs():
    for k in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]: del sys.modules[k]
    _mod("halo"); _mod("halo.environments")
    _mod("halo.environments.environment_base", EnvironmentBase=_EnvironmentBase)
    _mod("halo.environments.episodes")
    _mod("halo.environments.episodes.episode_keys", COMPLETED_KEY="completed", EPISODE_INVALID_KEY="episode_invalid", EPISODE_INVALID_REASON_KEY="episode_invalid_reason", LAST_TURN_KEY="last_turn")
    _mod("halo.environments.episodes.episode_scoring", EpisodeGrade=object)
    _mod("halo.environments.episodes.messages", Message=object, StepOutcome=object, Trajectory=object)
    _mod("halo.inference"); _mod("halo.inference.response", ENGINE_CUT_FINISH_REASONS=("length", "max_tokens", "max_output_tokens"))


def load_spiral_env():
    """-> the module crater.spiral_env (real Halo if importable, else stubs)."""
    global STUBBED
    if CRATER not in sys.path: sys.path.insert(0, CRATER)
    try:
        for k in [k for k in sys.modules if k.startswith("crater.spiral_env")]: del sys.modules[k]
        return importlib.import_module("crater.spiral_env")
    except ImportError:
        _install_stubs(); STUBBED = True
        for k in [k for k in sys.modules if k.startswith("crater.spiral_env")]: del sys.modules[k]
        return importlib.import_module("crater.spiral_env")
