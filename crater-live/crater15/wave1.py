#!/usr/bin/env python3
"""Wave 1 of the teacher dataset: ONE game per map type T1..T8 (the first manifest game of each type). Alias of
  python3 -m crater15.dataset_gen run --per-type 1 --go --wave wave1
  python3 -m crater15.wave1 --go            run it (needs the owner's go; real model calls; hard cap 0.60 USD wave, 0.15 per game)
  python3 -m crater15.wave1 --dry-run       lists the 8 games (kind, seed, starts, wind, first prompt chars, worst/expected cost); no key, nothing sent
  touch crater15/runs_wave1/STOP            stop cleanly; rerun the same command to continue (finished games are skipped, a half-played one is replayed)
Output crater15/runs_wave1/<kind>-<seed>/calls.jsonl; wave file results/crater15_dataset/wave1.json (status per game). After: python3 -m crater15.wave1_record, python3 -m crater15.wave1_review."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater15 import dataset_gen as G


def main(argv=None):
    return G.main(["run", "--wave", "wave1", "--per-type", "1"] + list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__": main()
