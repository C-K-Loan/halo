"""Tests for tools/curve_charts_build.py (CPU only, stdlib only, no network).
Run: python3 tests/test_curve_charts.py   (from the crater folder; pytest also works)
"""
import csv, os, subprocess, sys, tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TOOLS = os.path.join(ROOT, "tools")
if TOOLS not in sys.path: sys.path.insert(0, TOOLS)
import curve_charts_build as cb

SYNTH = os.path.join(ROOT, "tests", "fixtures", "curve_metrics_synth.csv")


def test_synth_csv_written_and_parseable():
    assert os.path.exists(SYNTH), "synthetic fixture missing"
    with open(SYNTH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and list(rows[0].keys()) == cb.FIELDS
    runs = {r["run"] for r in rows}
    assert runs == {"T2_sft", "T4_selfplay_f1", "T4b_selfplay_base"}, runs
    stacks = {r["stack"] for r in rows}
    assert "modal" in stacks and "gpuhost3090" in stacks, stacks
    assert len(rows) > 100


def test_read_csv_points_sorted_and_typed():
    pts, bad = cb.read_csv(SYNTH)
    assert bad == 0 and pts
    lst = pts[("T2_sft", "score")]
    xs = [p["x"] for p in lst]
    assert xs == sorted(xs), "points not sorted by x"
    assert all(isinstance(p["val"], float) for p in lst)
    raws = [p["x_raw"] for p in lst]
    assert "final" in raws and raws[-1] == "final", "non-numeric step 'final' must sort last"
    assert all(p["seed"] and p["stack"] for p in lst)


def test_read_csv_missing_file_returns_none():
    pts, bad = cb.read_csv("/tmp/does-not-exist-curve.csv")
    assert pts is None and bad == 0


def test_derived_shares():
    pts, _ = cb.read_csv(SYNTH)
    series = dict(cb.series_for(pts, {"id": "win_share", "share": ("win", "games")}))
    assert set(series) == {"T2_sft", "T4_selfplay_f1", "T4b_selfplay_base"}
    p = series["T2_sft"][0]
    win = pts[("T2_sft", "win")][0]["val"]; games = pts[("T2_sft", "games")][0]["val"]
    assert abs(p["val"] - win / games) < 1e-12
    # fallback: no games row -> raw value kept
    pts2 = {("r", "win"): [dict(x_raw="1", x=1.0, val=7.0, seed="0", stack="modal")],
            ("r", "loss"): [dict(x_raw="1", x=1.0, val=3.0, seed="0", stack="modal")]}
    s = cb.series_for(pts2, {"id": "win_share", "share": ("win", "games")})
    assert s[0][1][0]["val"] == 7.0


def test_stack_markers_differ():
    assert cb.stack_marker("modal")[0] == "circle" and cb.stack_marker("modal")[1] is True
    assert cb.stack_marker("gpuhost3090")[0] == "diamond" and cb.stack_marker("gpuhost3090")[1] is False


def test_build_html_content():
    pts, bad = cb.read_csv(SYNTH)
    h = cb.build_html(pts, "tests/fixtures/curve_metrics_synth.csv", synth=True, n_bad=bad)
    for needle in ["<svg", "<polyline", "MEASURED run=T2_sft", "MEASURED run=T4b_selfplay_base",
                   "stack=modal", "stack=gpuhost3090", cb.FOOTNOTE, "SYNTHETIC DATA", "weapon_share_bazooka",
                   "reply_tokens_per_call", "<title>"]:
        assert needle in h, needle
    assert h.count("<svg") == len(cb.SPECS) + 1, "one svg per chart + legend"


def test_missing_metric_gives_empty_note_no_crash():
    pts = {("T2_sft", "score"): [dict(x_raw="25", x=25.0, val=0.55, seed="0", stack="modal")]}
    spec = next(s for s in cb.SPECS if s["id"] == "hit_rate")
    svg = cb.chart_svg(spec, cb.series_for(pts, spec))
    assert "no data for this metric" in svg and "<polyline" not in svg
    h = cb.build_html(pts, "x.csv", synth=False)
    assert h.count("no data for this metric") == len(cb.SPECS) - 1


def test_main_end_to_end_tmp_out():
    out = os.path.join(tempfile.mkdtemp(prefix="curve-charts-test-"), "curves.html")
    rc = cb.main(["--csv", SYNTH, "--out", out])
    assert rc == 0 and os.path.exists(out)
    h = open(out, encoding="utf-8").read()
    assert "<svg" in h and cb.FOOTNOTE in h and "SYNTHETIC DATA" not in h  # explicit --csv is not flagged synth


def test_main_falls_back_to_synth_when_csv_missing():
    d = tempfile.mkdtemp(prefix="curve-charts-test-")
    out = os.path.join(d, "curves.html")
    rc = cb.main(["--csv", os.path.join(d, "nope.csv"), "--out", out])
    assert rc == 0
    h = open(out, encoding="utf-8").read()
    assert "SYNTHETIC DATA" in h and "MEASURED run=T2_sft" in h


def test_cli_subprocess():
    out = os.path.join(tempfile.mkdtemp(prefix="curve-charts-test-"), "cli.html")
    p = subprocess.run([sys.executable, os.path.join(TOOLS, "curve_charts_build.py"), "--csv", SYNTH, "--out", out],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-400:]
    assert os.path.exists(out) and "<svg" in open(out, encoding="utf-8").read()


if __name__ == "__main__":
    g = dict(globals())
    ok = bad = 0
    for name, fn in list(g.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); ok += 1; print("ok  ", name)
            except Exception as e:
                bad += 1; print("FAIL", name, repr(e))
                import traceback; traceback.print_exc()
    print(f"{ok} passed, {bad} failed")
    sys.exit(1 if bad else 0)
