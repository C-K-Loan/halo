"""Matplotlib drawing of a Crater match state: terrain, water, worms with HP, mines, crates, and the shot paths of the last round."""
import io, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from PIL import Image
from crater import sim

BLUE, ORANGE = "#2f6fdb", "#e0731f"   # human, model
BLAST_R = {"bazooka": 6.0, "grenade": 6.0}


def draw(game, human_seat, last=None, title="", pv=None):
    s = game.s; h = s.heights; W = sim.W
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=80)
    top = max(max(h), 30) + 14
    ax.set_xlim(0, W); ax.set_ylim(-3, top); ax.set_facecolor("#dcecf7")
    ax.fill_between([0, W], -3, 0, color="#3b7fc4", step=None)                                     # water line
    xs = [i for i in range(W) for _ in (0, 1)]; ys = [v for v in h for _ in (0, 1)]
    xs2 = [x + (1 if k % 2 else 0) for k, x in enumerate(xs)]
    ax.fill_between(xs2, 0, ys, color="#8a6a3b"); ax.plot(xs2, ys, color="#4e3a1c", lw=1)
    for i, v in enumerate(h):
        if v == 0: ax.add_patch(plt.Rectangle((i, -3), 1, 3, color="#3b7fc4"))
    for x in s.mines: ax.plot([x + .5], [h[x] + .8], marker="^", color="#c0392b", ms=8, mec="k")
    for x in s.crates: ax.plot([x + .5], [h[x] + 1.2], marker="s", color="#f1c40f", ms=8, mec="k")
    if last:
        for t, sh in enumerate(last["shots"]):
            if not sh.get("fired"): continue
            col = BLUE if t == human_seat else ORANGE
            for st in last["steps"]:
                sp = st["shots"][t]
                if sp and sp.get("fired") and sp.get("path"):
                    p = sp["path"]; ax.plot([q[0] + .5 for q in p], [q[1] for q in p], "--", color=col, lw=1.1, alpha=.55)
                    ix, iy, out = sp["impact"]
                    if out in ("ground", "worm", "fuse", "collision"):
                        ax.add_patch(Circle((ix, iy), BLAST_R.get(sp["weapon"], 6), color=col, alpha=.18)); ax.plot([ix], [iy], "x", color=col, ms=7)
    for w in s.worms:
        col = BLUE if w.team == human_seat else ORANGE
        if w.alive:
            ax.plot([w.x + .5], [h[w.x] + 1.6], "o", color=col, ms=13, mec="k")
            ax.text(w.x + .5, h[w.x] + 4.5, f"{'YOU' if w.team == human_seat else 'MODEL'} {w.hp}hp\nx={w.x}", ha="center", va="bottom", fontsize=8, color=col, weight="bold")
        else:
            ax.text(w.x + .5, h[w.x] + 2, "dead", ha="center", color=col)
    if pv: _preview(ax, pv, h)
    ax.set_xticks(range(0, W + 1, 10)); ax.tick_params(labelsize=7); ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    return Image.open(buf).convert("RGB")


PV = "#12a150"      # preview: green, solid ghost + dotted flight; last round's shots stay blue/orange dashed


def _preview(ax, pv, h):
    ox, oy = pv["origin"]; a = math.radians(pv["angle"])
    if pv["ghost"] != pv["from"]:
        ax.plot([pv["ghost"] + .5], [h[pv["ghost"]] + 1.6], "o", mfc="none", mec=BLUE, mew=2, ms=15, zorder=6)
        ax.annotate("", xy=(pv["ghost"] + .5, h[pv["ghost"]] + 4), xytext=(pv["from"] + .5, h[pv["from"]] + 4), arrowprops=dict(arrowstyle="->", color=BLUE, ls=":", lw=1.2))
    ax.annotate("", xy=(ox + 9 * math.cos(a), oy + 9 * math.sin(a)), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color=PV, lw=2.6), zorder=7)
    ax.text(ox + 10 * math.cos(a), oy + 10 * math.sin(a) + 1, f"{pv['angle']}\u00b0", color=PV, fontsize=8, weight="bold", ha="center", zorder=7)
    p = pv["path"]; ax.plot([q[0] for q in p], [q[1] for q in p], ":", color=PV, lw=2.2, zorder=6)
    ix, iy, out = pv["impact"]
    if pv["blast"]:
        ax.add_patch(Circle((ix, iy), pv["blast"], fill=False, ec=PV, lw=1.8, ls="-", zorder=6)); ax.plot([ix], [iy], "x", color=PV, ms=9, mew=2.5, zorder=7)
    elif p: ax.plot([p[-1][0]], [p[-1][1]], "x", color="#888", ms=8)
