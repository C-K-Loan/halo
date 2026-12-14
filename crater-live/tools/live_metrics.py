#!/usr/bin/env python3
""" LIVE training-loss monitor, runner side only (the trainer is not touched, nothing is added to its step).
Parses the trainer's stdout lines as they arrive and appends one JSON row per training step to a local JSONL, plus a status.json for the page.
  results/live/<run>/metrics_live.jsonl   one row per step: {t, step, total, loss, lr, grad_norm, tokens_per_s, [reward_mean, valid_rate, cut_rate, update], stage}
  results/live/<run>/status.json          {run, stage, step, total, start_epoch, end_epoch, gpus, rate, cap_usd, last_update, state}
  results/live/<run>/...              the same two files (local files only)
Formats understood (all tolerant; garbage and half lines are skipped, nothing here ever raises into the caller):
  trl/Halo stdout dict, values may be strings:  {'loss': '11.8', 'grad_norm': '6.312', 'learning_rate': '0.00015', ..., 'epoch': '0.1'}  (tqdm '5/20 [' text glued in front is used for step/total)
  Halo update row (T4): {... 'step_time_seconds': .., 'step_tokens_per_second': .., 'episode/reward': ..}  and JSON dicts, one per line
  plain 'key=value' pairs on a line that starts with 'step'.
CLI:  live_metrics.py --run R [--stage S --gpus N --rate 4.75 --cap-usd C --total T] --follow FILE      tail a log file (e.g. W/stages/T2_sft/stage.log); '-' = stdin
      live_metrics.py --run R --replay FILE --speed 20     replay a recorded log at accelerated speed (test)
Tail the numbers:  tail -f results/live/<run>/metrics_live.jsonl"""
import argparse, ast, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
LIVE_DIRS = [os.path.join(ROOT, "results", "live"), os.path.join(ROOT, "research", "kb", "live")]
DICT_RE = re.compile(r"\{[^{}]*\}")
PROG_RE = re.compile(r"(\d+)/(\d+)\s*\[")
ALIASES = {"loss": ("loss", "train/loss"), "lr": ("learning_rate", "lr"), "grad_norm": ("grad_norm", "train/grad_norm"),
           "tokens_per_s": ("step_tokens_per_second", "tokens_per_second", "tokens/s"),
           "reward_mean": ("reward_mean", "episode/reward", "reward", "rewards/mean", "reward/mean", "mean_reward", "episode/reward_mean"),
           "valid_rate": ("valid_rate", "episode/valid_rate", "valid", "valid_frac", "episode/valid"),
           "cut_rate": ("cut_rate", "episode/cut_rate", "cut_off_rate", "cut_frac", "episode/cut", "episode/truncated_rate"),
           "update": ("update", "update_index", "async/update", "global_step")}


def num(x):
    try: v = float(x)
    except (TypeError, ValueError): return None
    return v if v == v and abs(v) != float("inf") else None


def parse_dict(text):
    """first dict-looking {...} in text -> dict or None (python repr or JSON)."""
    for m in DICT_RE.finditer(text):
        s = m.group(0)
        for fn in (json.loads, ast.literal_eval):
            try:
                d = fn(s)
                if isinstance(d, dict): return d
            except Exception: pass
    return None


def parse_kv(text):
    if not re.match(r"\s*(\[?step|update)\b", text, re.I): return None
    d = {k: v for k, v in re.findall(r"([A-Za-z_/]+)\s*[=:]\s*(-?[0-9.]+(?:[eE][-+]?\d+)?)", text)}
    return d or None


def row_from(d):
    out = {}
    if "train_runtime" in d: return None                      # trl end-of-training summary, not a step
    for k, names in ALIASES.items():
        for n in names:
            v = num(d.get(n))
            if v is not None: out[k] = v; break
    if "loss" not in out and "reward_mean" not in out: return None
    if "step" in d and num(d["step"]) is not None: out["step"] = int(num(d["step"]))
    if "epoch" in d and num(d["epoch"]) is not None: out["epoch"] = num(d["epoch"])
    if "num_attended_tokens_seen" in d and num(d["num_attended_tokens_seen"]) is not None: out["_tok_seen"] = num(d["num_attended_tokens_seen"])
    if num(d.get("step_time_seconds")) is not None: out["step_time_s"] = num(d["step_time_seconds"])
    return out


class Live:
    def __init__(self, run, stage="", gpus=1, rate=4.75, cap_usd=None, total=None, dirs=None, start=None, replay_speed=None):
        self.run = run; self.stage = stage; self.gpus = gpus; self.rate = rate; self.cap = cap_usd; self.total = total
        self.dirs = [os.path.join(d, run) for d in (dirs or LIVE_DIRS)]
        self.start = start if start is not None else time.time(); self.end = None; self.buf = ""; self.step = 0; self.n = 0
        self.prev_tok = None; self.prev_t = None; self.last = {}; self.off = False; self.speed = replay_speed
        self._safe(self._init_dirs)

    # --- never raises -------------------------------------------------
    def _safe(self, fn, *a):
        if self.off: return None
        try: return fn(*a)
        except Exception as e:
            self.err = repr(e); return None

    def _init_dirs(self):
        for d in self.dirs: os.makedirs(d, exist_ok=True)
        self._runs_index(); self._status("running")

    def _runs_index(self):
        for base in {os.path.dirname(d) for d in self.dirs}:
            p = os.path.join(base, "runs.json")
            try: runs = json.load(open(p))
            except Exception: runs = []
            runs = [r for r in runs if r != self.run] + [self.run]
            self._atomic(p, json.dumps(runs[-50:]))

    @staticmethod
    def _atomic(path, text):
        tmp = path + ".tmp"
        with open(tmp, "w") as fh: fh.write(text)
        os.replace(tmp, path)

    def _status(self, state="running"):
        s = {"run": self.run, "stage": self.stage, "step": self.step, "total": self.total, "rows": self.n, "start_epoch": self.start, "end_epoch": self.end,
             "gpus": self.gpus, "rate": self.rate, "cap_usd": self.cap, "last_update": time.time(), "state": state, "last": self.last}
        for d in self.dirs: self._atomic(os.path.join(d, "status.json"), json.dumps(s))

    def set_stage(self, stage, total=None, restart_clock=False):
        self.stage = stage
        if total: self.total = total
        if restart_clock: self.start = time.time()
        self._safe(self._status)

    def finish(self, state="done"):
        self.end = time.time(); self._safe(self._status, state)

    def feed(self, text, stage=None):
        """text = any chunk of stdout (may hold several lines, \\r tqdm updates, or half a line). Returns number of rows written."""
        return self._safe(self._feed, text, stage) or 0

    def _feed(self, text, stage):
        if stage and stage != self.stage: self.set_stage(stage)
        self.buf += text.replace("\r", "\n"); parts = self.buf.split("\n"); self.buf = parts.pop()
        if len(self.buf) > 200000: self.buf = ""
        w = 0
        for ln in parts: w += self._line(ln)
        return w

    def _line(self, ln):
        m = None
        for m in PROG_RE.finditer(ln): pass
        if m:
            self.step = int(m.group(1))
            if int(m.group(2)) > 1: self.total = int(m.group(2))
        rows = []
        if "{" in ln:
            for part in re.split(r"(?<=\})\s+(?=\{)", ln) if ln.count("{") > 1 else [ln]:
                d = parse_dict(part)
                if d: rows.append(d)
        if not rows:
            d = parse_kv(ln)
            if d: rows.append(d)
        w = 0
        for d in rows:
            r = row_from(d)
            if not r: continue
            self.n += 1; now = time.time(); tok = r.pop("_tok_seen", None)
            if "step" not in r: r["step"] = self.step if (m and self.step >= self.last.get("step", 0)) else self.last.get("step", 0) + 1
            self.step = r["step"]
            if "tokens_per_s" not in r and tok is not None and self.prev_tok is not None and self.prev_t and now > self.prev_t:
                r["tokens_per_s"] = round((tok - self.prev_tok) / ((now - self.prev_t) * (self.speed or 1.0)), 1)
            if tok is not None: self.prev_tok, self.prev_t = tok, now
            r.update(t=round(now, 2), total=self.total, stage=self.stage, run=self.run)
            for d_ in self.dirs:
                with open(os.path.join(d_, "metrics_live.jsonl"), "a") as fh: fh.write(json.dumps(r) + "\n")
            self.last = r; w += 1
        if w: self._status()
        return w


def follow(live, path, poll=0.5, stop_idle=None, speed=None):
    idle = 0.0
    fh = sys.stdin if path == "-" else open(path, errors="ignore")
    while True:
        chunk = fh.readline() if fh is sys.stdin else fh.read(65536)
        if chunk:
            idle = 0.0; live.feed(chunk)
            if speed: time.sleep(max(0.0, 0.05 / speed))
        else:
            if fh is sys.stdin or (stop_idle is not None and idle >= stop_idle): break
            time.sleep(poll); idle += poll
    live.finish()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True); ap.add_argument("--stage", default=""); ap.add_argument("--gpus", type=int, default=1); ap.add_argument("--rate", type=float, default=4.75)
    ap.add_argument("--cap-usd", type=float); ap.add_argument("--total", type=int); ap.add_argument("--follow"); ap.add_argument("--replay"); ap.add_argument("--speed", type=float, default=20.0)
    ap.add_argument("--live-dir", action="append", help="override output base dirs (default results/live and results/live)")
    a = ap.parse_args(argv)
    live = Live(a.run, a.stage, a.gpus, a.rate, a.cap_usd, a.total, dirs=a.live_dir, replay_speed=a.speed if a.replay else None)
    if a.replay: follow(live, a.replay, stop_idle=0.0, speed=a.speed)
    elif a.follow: follow(live, a.follow)
    else: ap.error("--follow FILE or --replay FILE")
    return 0


if __name__ == "__main__": sys.exit(main())
