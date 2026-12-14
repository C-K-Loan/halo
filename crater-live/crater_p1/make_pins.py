"""Regenerate pins.json: sha256 of the teacher-builder files crater_p1 imports + three golden prompt hashes. Run after an INTENDED change: `python3 -m crater_p1.make_pins` (from the tree root)."""
from __future__ import annotations
import hashlib, json, os
from . import _link
FILES = ["crater15/prompt.py", "crater15/parse.py", "crater15/par_sim.py", "crater15/wording.py", "crater15/base_wrapper.py", "crater15/dataset_maps.py",
         "crater15/seed_ranges.py", "crater15/seed_guard.py", "crater15/templates/P1.txt", "crater/sim.py", "crater/protocol.py"]

def main():
    pins = {"files": {f: _link.sha(os.path.join(_link.ROOT, f)) for f in FILES}}
    from . import core
    gold = []
    for upd, slot in ((0, 0), (1, 7), (2, 40)):
        ep = core.SeatEpisode(20261215, upd, slot)
        gold.append({"update": upd, "slot": slot, "seed": ep.seed, "prompt_sha256": hashlib.sha256(ep.own_prompt().encode()).hexdigest()})
    pins["golden_prompts"] = gold
    json.dump(pins, open(_link.PINS, "w"), indent=1); print("wrote", _link.PINS, len(FILES), "files")

if __name__ == "__main__":
    main()
