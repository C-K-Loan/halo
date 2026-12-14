""" self-play map index wraps for stride > 1 (T4 died at step 112 on the old hard refusal); maps below the old limit are unchanged; stride 1 (spiral_env equality) still refuses."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crater_p1 import core as C
def main():
    for u in (1, 50, 111):                                    # below 14,285 games per run: byte-identical seeds to the old code (m = (u*256+slot)//2 < 14285)
        assert C.selfplay_map(20261212, u, 16, 256, 2, j=0, stride=7)[2] == (u * 256 + 16) // 2
    for u in (112, 150, 199):                                 # beyond: no refusal, valid self-play seeds
        for slot in (0, 16, 255): r = C.resolve_map(20261212, u, slot, 256, 2); assert r["seed"] > 70_000_000 and r["start_ok"] in (True, False)
    try: C.selfplay_map(20261212, 900, 3, 256, 2, j=0, stride=1); raise SystemExit("stride 1 must still refuse")
    except RuntimeError: pass
    print("all passed")
if __name__ == "__main__": main()
