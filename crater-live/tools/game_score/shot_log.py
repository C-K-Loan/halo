""" PURELY ADDITIVE per-shot log of a finished game (post hoc, read-only on the game object): one JSON row per fired shot to an EXTRA file (shots.jsonl).
Never touches scoring, game flow or the existing result rows. Direct-blast damage of each shot on BOTH worms (same formula as crater_p1.core._shot_stats / crater15.aim_replay.BLASTS);
chain reactions, falls and mines are not attributed. Never raises (returns [] and an error row on failure)."""
import json, os, threading
_LOCK = threading.Lock()
IMPACT_ON_MAP = ("ground", "worm", "fuse", "collision")


def _steps(game, mode):
    recs = game.rounds if mode == "par_sim" else game.turns
    for ri, rec in enumerate(recs or []):
        for st in rec.get("steps", []): yield ri, rec, st


def shot_rows(game, mode, game_id, seat_a):
    out = []
    try:
        from crater15 import aim_replay as AR
        for ri, rec, st in _steps(game, mode):
            for team, sh in enumerate(st.get("shots") or [None, None]):
                if not (sh and sh.get("fired")): continue
                ix, iy, how = sh["impact"]; row = {"game": game_id, "mode": mode, "round": ri, "step": st.get("step"), "shooter_seat": team, "shooter": "a" if team == seat_a else "b",
                       "weapon": sh.get("weapon"), "impact": [ix, iy], "impact_kind": how, "off_map": how not in IMPACT_ON_MAP, "dmg_enemy": 0, "dmg_self": 0}
                if how in IMPACT_ON_MAP:
                    sp = AR.BLASTS[sh["weapon"]]; h = st["heights_mid"]; am = st["after_move"]
                    def hit(w):
                        if am["hp"][w] <= 0: return 0
                        x = am["x"][w]; d = ((x + 0.5 - ix) ** 2 + (h[x] + 1.0 - iy) ** 2) ** 0.5
                        return max(1, round(sp["damage"] * (1.0 - d / sp["radius"]))) if d < sp["radius"] else 0
                    row["dmg_enemy"], row["dmg_self"] = hit(1 - team), hit(team)
                out.append(row)
    except Exception as e:
        out.append({"game": game_id, "error": f"{type(e).__name__}: {e}"[:160]})
    return out


def append_rows(path, rows):
    if not (path and rows): return
    try:
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        with _LOCK:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try: os.write(fd, data)
            finally: os.close(fd)
    except Exception: pass
