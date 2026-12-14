"""crater_p1: the P1 SELF-PLAY environment for Halo (Crater 1.5 simultaneous play, prompt P1, base wrapper, SPIRAL rewards).
Importing this package needs NO Halo and no torch (core.py is pure python); halo_env.py is the Halo adapter (registered as `crater_p1_selfplay`).
It does NOT vendor the teacher builder: it imports crater15 (prompt/parse/par_sim/wording/base_wrapper/dataset_maps/seed_*) and crater (sim, protocol) from
the SAME tree, so the prompt cannot drift from the teacher data; `check_pins()` (crater_p1/pins.json, made by make_pins.py) refuses a changed copy.
LAUNCH LAYOUT: the directory that holds `crater/`, `crater15/` and `crater_p1/` side by side (and crater15/templates/P1.txt) must be on PYTHONPATH of the
trainer and of every Ray actor (the code snapshot tar must contain all three packages and halo-image/registry.py)."""
__version__ = "1"
from .core import run_games, play_episode, SeatEpisode, selfplay_map, resolve_map    # noqa: E402,F401  (pure python; the Halo adapter is crater_p1.halo_env)
