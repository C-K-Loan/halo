""" audit helpers. READ-ONLY use of engines/datasets (imports only). Replays every finished game from calls.jsonl through the engines (same as alt_rubrics.alt_game / sim_game)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from crater15 import alt_rubrics as AR, alt_dataset_gen as AG, dataset_gen as G, dataset_maps as D, par_sim as P, alt_sim as AS
from crater15.alt_config import CFG
ALT_DIR = CFG.run_dir; SIM_DIR = os.path.join(D.OUT_DIR, "run")
IDLE = {"weapon": "bazooka", "angle": 90, "power": 1, "order": ["walk"], "move": 0}   # truly idle: NO shot (rubrics.IDLE fires a 1-power lob that lands on the idler own head: 36 hp, see s1 notes)

def alt_games():
    ma = AG.load_manifest()
    for g in ma["games"]:
        if g.get("status") != "active": continue
        sm, d = AG.find_summary(g, ALT_DIR)
        if sm and sm["status"] == "completed":
            rep = AR.alt_game(sm, d)
            if rep: yield g, sm, d, rep

def sim_games():
    ms = json.load(open(CFG.sim_manifest))
    for g in ms["games"]:
        if g.get("status") != "active": continue
        sm, d = G.find_summary(g, SIM_DIR, "games")
        if sm and sm["status"] == "completed":
            rep = AR.sim_game(sm, d)
            if rep: yield g, sm, d, rep
