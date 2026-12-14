#!/usr/bin/env python3
"""Build results/curve_eval/crater15-curves.html: one inline-SVG line chart per curve-eval metric.

Reads results/curve_eval/curve_metrics.csv (columns: run, step_or_update, metric, value, seed, stack;
written by tools/curve_eval.py). One chart per metric, x = step_or_update (SFT step for T2_sft,
update for T4 runs), one line per run, points labelled, hover <title> tooltips with the MEASURED
label + run id. Points are marked by stack: filled circle = Modal-evaluated, open diamond = 3090
(gpuhost) stack. Missing data renders an empty-chart note, never a crash. If the CSV does not exist
yet, a synthetic fixture is written to tests/fixtures/curve_metrics_synth.csv and used instead
(the page says so in a banner).

CPU only, standard library only, no network, no external requests. Run from the crater folder:
    python3 tools/curve_charts_build.py [--csv PATH] [--out PATH]
Defaults: --csv results/curve_eval/curve_metrics.csv --out results/curve_eval/crater15-curves.html
"""
import argparse, csv, html, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
DEFAULT_CSV = os.path.join(ROOT, "results", "curve_eval", "curve_metrics.csv")
DEFAULT_OUT = os.path.join(ROOT, "research", "kb", "crater15-curves.html")
SYNTH_CSV = os.path.join(ROOT, "tests", "fixtures", "curve_metrics_synth.csv")
FIELDS = ["run", "step_or_update", "metric", "value", "seed", "stack"]

RUN_ORDER = ["T2_sft", "T4_selfplay_f1", "T4b_selfplay_base"]  # x = SFT step for T2_sft, update for T4 runs
RUN_COLORS = ["#2b7a4b", "#c4552b", "#2b6fb0", "#7a5a9a", "#8a6d1c", "#b03a6e"]

# Chart specs. "metric": raw CSV metric. "share": (numerator metric, denominator metric) -> derived share.
SPECS = [
    {"id": "score", "title": "Score vs bot:naive:12 (mean game score)", "metric": "score", "fmt": "{:.3f}"},
    {"id": "win_share", "title": "W/D/L share - win share of games", "share": ("win", "games"), "fmt": "{:.3f}"},
    {"id": "draw_share", "title": "W/D/L share - draw share of games", "share": ("draw", "games"), "fmt": "{:.3f}"},
    {"id": "loss_share", "title": "W/D/L share - loss share of games", "share": ("loss", "games"), "fmt": "{:.3f}"},
    {"id": "end_own_invalid_share", "title": "Games ended invalid (own), share of games", "share": ("end_own_invalid", "games"), "fmt": "{:.3f}"},
    {"id": "hit_rate", "title": "Hit rate (shots with enemy damage > 0 / shots)", "metric": "hit_rate", "fmt": "{:.3f}"},
    {"id": "self_damage_per_game", "title": "Self-damage per game", "metric": "self_damage_per_game", "fmt": "{:.2f}"},
    {"id": "net_negative_shot_share", "title": "Net-negative shots (self dmg > enemy dmg), share", "metric": "net_negative_shot_share", "fmt": "{:.3f}"},
    {"id": "damage_dealt_per_game", "title": "Damage dealt per game", "metric": "damage_dealt_per_game", "fmt": "{:.2f}"},
    {"id": "damage_taken_per_game", "title": "Damage taken per game", "metric": "damage_taken_per_game", "fmt": "{:.2f}"},
    {"id": "mean_rounds", "title": "Rounds per game (mean)", "metric": "mean_rounds", "fmt": "{:.1f}"},
    {"id": "weapon_share_bazooka", "title": "Bazooka share of shots", "metric": "weapon_share_bazooka", "fmt": "{:.3f}"},
    {"id": "offmap_shot_share", "title": "Off-map shots, share", "metric": "offmap_shot_share", "fmt": "{:.3f}"},
    {"id": "reply_tokens_per_call", "title": "Reply tokens per call (mean)", "metric": "reply_tokens_per_call", "fmt": "{:.0f}"},
]
FOOTNOTE = "GAME SKILL vs bot:naive:12, 240 games, seed in CSV"


# ---------- CSV ----------
def read_csv(path):
    """-> (points, n_bad) where points = {(run, metric): [ {x_raw,x,val,seed,stack}, ... ]} sorted by x."""
    pts, bad = {}, 0
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    run = (r.get("run") or "").strip(); met = (r.get("metric") or "").strip()
                    x_raw = (r.get("step_or_update") or "").strip(); val = float(str(r.get("value")).strip())
                except Exception:
                    bad += 1; continue
                if not run or not met: bad += 1; continue
                try: x = float(x_raw)
                except Exception: x = None  # non-numeric (e.g. "final"): ordinal assigned below
                pts.setdefault((run, met), []).append(
                    {"x_raw": x_raw, "x": x, "val": val, "seed": (r.get("seed") or "").strip(), "stack": (r.get("stack") or "").strip()})
    except FileNotFoundError:
        return None, 0
    for lst in pts.values():
        base = max((p["x"] for p in lst if p["x"] is not None), default=0.0)
        n = 0
        for p in lst:
            if p["x"] is None:
                n += 1; p["x"] = base + n * 0.5  # e.g. "final" sorts after the numeric steps
        lst.sort(key=lambda p: (p["x"], p["x_raw"]))
    return pts, bad


def write_synth_csv(path):
    """Deterministic synthetic curve_metrics.csv covering all three runs and both stacks."""
    rows = []
    def add(run, step, stack, seed, m):
        for k, v in m.items(): rows.append([run, str(step), k, v, seed, stack])
    def game_metrics(score, games, rounds, hit, bazooka):
        win = int(round(score * games * 0.85)); draw = int(round(games * 0.08)); loss = games - win - draw
        return {"score": score, "win": win, "draw": draw, "loss": loss, "games": games,
                "end_own_invalid": max(1, int(games * (0.12 - score * 0.08))), "end_opp_invalid": int(games * 0.01),
                "damage_dealt_per_game": round(60 + 90 * score, 2), "damage_taken_per_game": round(95 - 80 * score, 2),
                "mean_rounds": rounds, "a_calls": games * 6, "reply_tokens_per_call": round(520 + 300 * (1 - score), 1),
                "invalid_reply_share": round(0.02 + 0.10 * (1 - score), 4), "shots_per_game": round(5.5 - 1.5 * score, 2),
                "hit_rate": hit, "self_damage_per_game": round(6 - 4 * score, 2),
                "net_negative_shot_share": round(0.30 - 0.20 * score, 4), "offmap_shot_share": round(0.08 - 0.05 * score, 4),
                "weapon_share_bazooka": bazooka, "weapon_share_grenade": round(1 - bazooka - 0.15, 4), "minutes": 41.0}
    t2 = [("25", 0.55), ("50", 0.58), ("75", 0.61), ("100", 0.63), ("125", 0.66), ("150", 0.68), ("175", 0.70), ("200", 0.71), ("final", 0.73)]
    for step, sc in t2:  # T2_sft evaluated on Modal
        add("T2_sft", step, "modal", "20261217", game_metrics(sc, 240, round(9 - 3 * sc, 1), round(0.30 + 0.25 * sc, 4), round(0.10 + 0.05 * sc, 4)))
    for u in (10, 20, 30, 40):  # T4_selfplay_f1: Modal points + one 3090 point to show mixed stacks
        sc = round(0.52 + 0.006 * u, 3)
        add("T4_selfplay_f1", u, "modal", "20261217", game_metrics(sc, 240, round(10 - 0.05 * u, 1), round(0.33 + 0.004 * u, 4), round(0.12 + 0.002 * u, 4)))
    add("T4_selfplay_f1", 20, "gpuhost3090", "0", game_metrics(0.545, 240, 9.0, 0.36, 0.13))
    for u in (10, 20, 30, 40):  # T4b_selfplay_base evaluated locally on the 3090
        sc = round(0.48 + 0.004 * u, 3)
        add("T4b_selfplay_base", u, "gpuhost3090", "0", game_metrics(sc, 240, round(11 - 0.06 * u, 1), round(0.28 + 0.003 * u, 4), round(0.16 - 0.001 * u, 4)))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(FIELDS); w.writerows(rows)
    return len(rows)


# ---------- series ----------
def runs_of(pts):
    rs = sorted({k[0] for k in pts})
    return [r for r in RUN_ORDER if r in rs] + [r for r in rs if r not in RUN_ORDER]

def series_for(pts, spec):
    """-> [(run, [points])] for one chart spec; derived shares computed when spec has "share"."""
    out = []
    if "metric" in spec:
        for run in runs_of(pts):
            lst = pts.get((run, spec["metric"])) or []
            if lst: out.append((run, lst))
    else:
        num, den = spec["share"]
        for run in runs_of(pts):
            nums = pts.get((run, num)) or []
            if not nums: continue
            dens = {(p["x"], p["x_raw"]): p["val"] for p in (pts.get((run, den)) or [])}
            lst = []
            for p in nums:
                d = dens.get((p["x"], p["x_raw"]))
                if d: lst.append(dict(p, val=p["val"] / d))
                else: lst.append(p)  # no games row: fall back to the raw count
            out.append((run, lst))
    return out


def stack_marker(stack):
    s = (stack or "").lower()
    if "modal" in s: return ("circle", True, "")            # filled circle = Modal-evaluated
    if "3090" in s or "gpuhost" in s: return ("diamond", False, "4 2")  # open diamond = 3090 stack
    return ("square", False, "2 2")


def marker_svg(shape, cx, cy, color, filled, r=4.0, title=None):
    fill = color if filled else "#fff"
    if shape == "circle":
        el, tag = "<circle cx=%.1f cy=%.1f r=%.1f fill='%s' stroke='%s'" % (cx, cy, r, fill, color), "circle"
    elif shape == "diamond":
        d = r + 1.5
        el, tag = "<polygon points='%.1f,%.1f %.1f,%.1f %.1f,%.1f %.1f,%.1f' fill='%s' stroke='%s'" % (
            cx, cy - d, cx + d, cy, cx, cy + d, cx - d, cy, fill, color), "polygon"
    else:
        el, tag = "<rect x=%.1f y=%.1f width=%.1f height=%.1f fill='%s' stroke='%s'" % (cx - r, cy - r, 2 * r, 2 * r, fill, color), "rect"
    if title is None: return el + " />"
    return el + "><title>%s</title></%s>" % (html.escape(title), tag)


# ---------- SVG chart ----------
def chart_svg(spec, series, W=680, H=250, pad=36):
    allpts = [(run, p) for run, lst in series for p in lst]
    empty = "<svg viewBox='0 0 %d %d' width='100%%' style='max-width:%dpx' role=img aria-label='%s'><rect width=%d height=%d fill='none'/><text x=12 y=%d font-size=12 fill='currentColor'>n/m - no data for this metric yet (empty chart)</text></svg>" % (
        W, H, W, html.escape(spec["title"]), W, H, H // 2)
    if not allpts: return empty
    xs = [p["x"] for _, p in allpts]; ys = [p["val"] for _, p in allpts]
    x0, x1 = min(xs), max(xs); lo, hi = min(ys), max(ys)
    pad2 = 1e-9 if hi == lo else (hi - lo) * 0.08
    lo -= pad2; hi += pad2
    if x1 == x0: x1 = x0 + 1
    def f(x, y): return (pad + (x - x0) / (x1 - x0) * (W - 2 * pad), H - pad - (y - lo) / (hi - lo) * (H - 2 * pad))
    s = ["<svg viewBox='0 0 %d %d' width='100%%' style='max-width:%dpx' role=img aria-label='%s'>" % (W, H, W, html.escape(spec["title"]))]
    for i in range(5):
        v = lo + (hi - lo) * i / 4; _, y = f(x0, v)
        s.append("<line x1=%d x2=%d y1=%.1f y2=%.1f stroke='#8a948d' stroke-opacity=.3 /><text x=2 y=%.1f font-size=9 fill='currentColor'>%.4g</text>" % (pad, W - pad, y, y, y + 3, v))
    for run, lst in series:
        color = run_color(run)
        pts = " ".join("%.1f,%.1f" % f(p["x"], p["val"]) for p in lst)
        s.append("<polyline fill=none stroke='%s' stroke-width=1.8 points='%s' />" % (color, pts))
    label_all = len(allpts) <= 30
    for run, lst in series:
        color = run_color(run)
        for p in lst:
            px, py = f(p["x"], p["val"])
            shape, filled, _ = stack_marker(p["stack"])
            tip = "MEASURED run=%s step_or_update=%s metric=%s value=%.6g seed=%s stack=%s" % (
                run, p["x_raw"], spec["id"], p["val"], p["seed"] or "n/a", p["stack"] or "n/a")
            s.append(marker_svg(shape, px, py, color, filled, title=tip))
            if label_all or p is lst[-1]:
                s.append("<text x=%.1f y=%.1f font-size=8 fill='%s' text-anchor=middle>%s</text>" % (px, py - 6, color, html.escape(spec["fmt"].format(p["val"]))))
    xlab = sorted({(p["x"], p["x_raw"]) for _, lst in series for p in lst})
    for xx, raw in xlab:
        px, _ = f(xx, lo)
        s.append("<text x=%.1f y=%d font-size=9 fill='currentColor' text-anchor=middle>%s</text>" % (min(max(px, pad), W - pad), H - 8, html.escape(raw)))
    s.append("</svg>")
    return "".join(s)


_RUN_COLOR = {}
def run_color(run):
    if run not in _RUN_COLOR:
        _RUN_COLOR[run] = RUN_COLORS[len(_RUN_COLOR) % len(RUN_COLORS)]
    return _RUN_COLOR[run]


def legend_svg(runs, stacks):
    s = ["<svg viewBox='0 0 680 30' width='100%' style='max-width:680px' role=img aria-label='legend'>"]
    x = 8
    for run in runs:
        s.append("<line x1=%d x2=%d y1=15 y2=15 stroke='%s' stroke-width=2.5 /><text x=%d y=19 font-size=11 fill='currentColor'>%s</text>" % (x, x + 22, run_color(run), x + 26, html.escape(run)))
        x += 26 + 8 * len(run) + 18
    for st in stacks:
        shape, filled, _ = stack_marker(st)
        s.append(marker_svg(shape, x + 6, 15, "#16201a", filled, 4.5))
        s.append("<text x=%d y=19 font-size=11 fill='currentColor'>= %s</text>" % (x + 14, html.escape(st or "n/a")))
        x += 14 + 9 * len(st or "n/a") + 24
    s.append("</svg>")
    return "".join(s)


# ---------- page ----------
CSS = ("body{font:14px/1.45 system-ui,sans-serif;margin:0;background:#edf1ec;color:#16201a}main{max-width:1180px;margin:0 auto;padding:16px}"
       "h1{font-size:20px}h2{font-size:15px;margin:22px 0 4px;border-bottom:1px solid #d2dad3}h3{font-size:13px;margin:14px 0 2px}"
       "code{background:#e3ebe5;padding:0 3px;border-radius:3px;font-size:12px}"
       "svg{background:#fff;border:1px solid #d2dad3;margin:6px 0}figure{margin:6px 0}figcaption{font-size:12px;opacity:.8}"
       ".banner{background:#f6e3d4;border:1px solid #c4552b;padding:6px 10px;border-radius:4px;font-size:13px}"
       ".foot{font-size:12px;opacity:.85;margin-top:24px;border-top:1px solid #d2dad3;padding-top:8px}"
       "@media(prefers-color-scheme:dark){body{background:#0e1411;color:#e5ece7}svg{background:#161e1a;border-color:#2a362f}"
       "h2{border-color:#2a362f}code{background:#1f2a24}.banner{background:#3a2417;border-color:#c4552b}}")

def build_html(pts, src_label, synth, n_bad=0, built=None):
    built = built or time.strftime("%Y-%m-%d %H:%M:%S %z")
    runs = runs_of(pts)
    stacks = sorted({p["stack"] for lst in pts.values() for p in lst})
    _RUN_COLOR.clear()
    for i, r in enumerate(runs): _RUN_COLOR[r] = RUN_COLORS[i % len(RUN_COLORS)]
    o = ["<h1>Crater 1.5 curve eval - training curves</h1>",
         "<p>Built: %s. Source: <code>%s</code>%s. Rebuild: <code>python3 tools/curve_charts_build.py</code> (crater folder). Static inline SVG, no external requests, LAN only.</p>" % (
             built, html.escape(src_label), " (%d rows with unparseable value skipped)" % n_bad if n_bad else "")]
    if synth:
        o.append("<p class=banner><b>SYNTHETIC DATA:</b> results/curve_eval/curve_metrics.csv does not exist yet; this page is built from the test fixture <code>tests/fixtures/curve_metrics_synth.csv</code>. Rebuild after a real curve_eval run to replace it.</p>")
    o.append("<p>One chart per metric; x = <code>step_or_update</code> (SFT step for T2_sft, rollout update for T4 runs); one line per run. Every point carries a hover tooltip: <b>MEASURED</b> + run id + step/update + value + seed + stack. Marker shape marks the evaluation stack (filled circle = Modal, open diamond = 3090 gpuhost).</p>")
    o.append(legend_svg(runs, stacks))
    for spec in SPECS:
        series = series_for(pts, spec)
        o.append("<h2>%s</h2>" % html.escape(spec["title"]))
        o.append("<figure>%s<figcaption>%s - %d run(s), %d point(s). All values MEASURED with run id in the tooltip.</figcaption></figure>" % (
            chart_svg(spec, series), html.escape(spec["id"]), len(series), sum(len(l) for _, l in series)))
    o.append("<p class=foot>Footnote: %s.<br>Metric keys come from tools/curve_eval.py (score, win/draw/loss, end_own_invalid, hit_rate, self_damage_per_game, net_negative_shot_share, damage_dealt/taken_per_game, mean_rounds, weapon_share_bazooka, offmap_shot_share, reply_tokens_per_call); W/D/L and own-invalid charts are shares of the games row for the same run and step/update. Page: results/curve_eval/crater15-curves.html.</p>" % html.escape(FOOTNOTE))
    return "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Crater 1.5 curve eval curves</title><style>%s</style><main>%s</main></html>" % (CSS, "\n".join(o))


def main(argv=None):
    ap = argparse.ArgumentParser(description="build results/curve_eval/crater15-curves.html from curve_metrics.csv")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--out", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    synth = False
    csv_path = a.csv
    if not os.path.exists(csv_path):
        if not os.path.exists(SYNTH_CSV):
            n = write_synth_csv(SYNTH_CSV)
            print("real CSV missing; wrote synthetic fixture %s (%d rows)" % (SYNTH_CSV, n), file=sys.stderr)
        csv_path = SYNTH_CSV; synth = True
        print("CSV %s not present; building from synthetic fixture %s" % (a.csv, csv_path), file=sys.stderr)
    pts, n_bad = read_csv(csv_path)
    if pts is None:
        pts, n_bad = {}, 0
        print("CSV unreadable/empty: %s -> page with empty-chart notes only" % csv_path, file=sys.stderr)
    page = build_html(pts, os.path.relpath(csv_path, ROOT), synth, n_bad)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f: f.write(page)
    print("wrote %s (%d bytes, %d metric keys, %d bad rows, synth=%s)" % (a.out, len(page), len(pts), n_bad, synth))
    return 0


if __name__ == "__main__":
    sys.exit(main())
