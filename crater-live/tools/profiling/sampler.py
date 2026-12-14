#!/usr/bin/env python3
""" background resource sampler. Stdlib only, nothing inside the training step, no GPU work.
    python3 tools/profiling/sampler.py RUN_DIR [--interval 10] [--vllm-port 8000] [--disk-path PATH] [--max-seconds N]
Every INTERVAL s (default 10, env CRATER_PROFILE_INTERVAL) it appends ONE row to RUN_DIR/profile/sampler.csv (header on first write, flush per row):
  nvidia-smi (utilization.gpu, memory.used/total, power, temp per GPU; silently skipped when absent), CPU % and load (/proc/stat, /proc/loadavg),
  RAM (/proc/meminfo), disk used on the volume path (os.statvfs), vLLM /metrics (running, waiting, KV cache %, TTFT histogram sum/count, token counters; blank when unreachable).
RUN_DIR/profile/sampler.heartbeat is rewritten every row (utc, rows, own CPU seconds). SIGTERM/SIGINT: one last row, clean exit 0. CRATER_PROFILE=0 disables (exit 0 at once).
Cost: one nvidia-smi call (~50-100 ms) per interval = ~1% of one core, 0 GPU time."""
import argparse, csv, json, os, re, signal, subprocess, sys, time, urllib.request

BASE_COLS = ["utc", "t", "seq", "cpu_pct", "load1", "load5", "load15", "ram_used_mb", "ram_total_mb", "disk_used_gb", "disk_total_gb"]
GPU_FIELDS = ["util", "mem_util", "mem_used_mib", "mem_total_mib", "power_w", "temp_c"]
VLLM_COLS = ["vllm_running", "vllm_waiting", "vllm_cache_pct", "vllm_ttft_sum", "vllm_ttft_count", "vllm_gen_tokens_total", "vllm_prompt_tokens_total"]
VLLM_NAMES = {"vllm:num_requests_running": "vllm_running", "vllm:num_requests_waiting": "vllm_waiting",
              "vllm:gpu_cache_usage_perc": "vllm_cache_pct", "vllm:kv_cache_usage_perc": "vllm_cache_pct",   # renamed in newer vLLM; same meaning (0-1)
              "vllm:time_to_first_token_seconds_sum": "vllm_ttft_sum", "vllm:time_to_first_token_seconds_count": "vllm_ttft_count",
              "vllm:generation_tokens_total": "vllm_gen_tokens_total", "vllm:prompt_tokens_total": "vllm_prompt_tokens_total"}


def gpu_cols(n): return [f"gpu{i}_{f}" for i in range(n) for f in GPU_FIELDS]
def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def read_cpu():
    """(busy jiffies, total jiffies) from the first line of /proc/stat."""
    try: p = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    except (OSError, ValueError): return None
    idle = p[3] + (p[4] if len(p) > 4 else 0)
    return sum(p[:8]) - idle, sum(p[:8])


def read_load():
    try: return open("/proc/loadavg").read().split()[:3]
    except OSError: return [None] * 3


def read_ram():
    try: m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if ":" in l}
    except (OSError, ValueError, IndexError): return None, None
    tot = m.get("MemTotal"); av = m.get("MemAvailable", m.get("MemFree"))
    return (round((tot - av) / 1024, 1), round(tot / 1024, 1)) if tot and av is not None else (None, None)


def read_disk(path):
    try: s = os.statvfs(path)
    except OSError: return None, None
    return round((s.f_blocks - s.f_bfree) * s.f_frsize / 1e9, 2), round(s.f_blocks * s.f_frsize / 1e9, 2)


def read_gpus(timeout=5.0):
    """{index: [util(SM busy %), mem_util(memory-controller busy %, = dmon mem), mem_used, mem_total, power, temp]} or {} when nvidia-smi is absent or fails."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError): return {}
    out = {}
    if r.returncode != 0: return out
    for line in r.stdout.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 7 and f[0].isdigit(): out[int(f[0])] = [num(x) for x in f[1:7]]
    return out


def read_vllm(port, timeout=2.0):
    """Sums every labelled series of the wanted metrics. {} when unreachable (silent)."""
    try: txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=timeout).read().decode("utf-8", "replace")
    except Exception: return {}
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.startswith("vllm:"): continue
        m = re.match(r"([\w:]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+|nan|NaN|inf|\+Inf)\s*$", line)
        if m and m.group(1) in VLLM_NAMES and num(m.group(2)) is not None: out[VLLM_NAMES[m.group(1)]] = out.get(VLLM_NAMES[m.group(1)], 0.0) + num(m.group(2))
    return out


class Sampler:
    def __init__(self, run_dir, interval=10.0, vllm_port=8000, disk_path=None, max_seconds=None, name="sampler", min_free_gb=1.0):
        self.dir = os.path.join(run_dir, "profile"); os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, name + ".csv"); self.hb = os.path.join(self.dir, name + ".heartbeat")
        self.interval, self.port, self.disk = interval, vllm_port, disk_path or run_dir
        self.min_free_gb = min_free_gb
        self.max_s, self.stop, self.seq, self.prev_cpu, self.cols = max_seconds, False, 0, read_cpu(), None
        signal.signal(signal.SIGTERM, self.on_sig); signal.signal(signal.SIGINT, self.on_sig)

    def on_sig(self, *_): self.stop = True

    def row(self):
        g = read_gpus(); cpu = read_cpu(); pct = None
        if cpu and self.prev_cpu and cpu[1] > self.prev_cpu[1]: pct = round(100.0 * (cpu[0] - self.prev_cpu[0]) / (cpu[1] - self.prev_cpu[1]), 1)
        self.prev_cpu = cpu; l1, l5, l15 = read_load(); ru, rt = read_ram(); du, dt = read_disk(self.disk)
        r = {"utc": time.strftime("%FT%TZ", time.gmtime()), "t": round(time.time(), 2), "seq": self.seq, "cpu_pct": pct, "load1": l1, "load5": l5, "load15": l15,
             "ram_used_mb": ru, "ram_total_mb": rt, "disk_used_gb": du, "disk_total_gb": dt}
        for i, vals in g.items():
            for f, v in zip(GPU_FIELDS, vals): r[f"gpu{i}_{f}"] = v
        r.update(read_vllm(self.port)); self.seq += 1
        return r, len(g)

    def open_csv(self, n_gpus):
        """The header is fixed by the first row of a file (a resumed stage appends under the old header; extra GPUs are dropped)."""
        if os.path.exists(self.path) and os.path.getsize(self.path) > 0:
            self.cols = next(csv.reader(open(self.path)))
            return open(self.path, "a", newline="")
        self.cols = BASE_COLS + gpu_cols(n_gpus) + VLLM_COLS
        f = open(self.path, "w", newline=""); csv.writer(f).writerow(self.cols); f.flush(); return f

    def write(self, fh, r):
        csv.writer(fh).writerow(["" if r.get(c) is None else r.get(c) for c in self.cols]); fh.flush()
        t = os.times()
        json.dump({"utc": r["utc"], "rows": self.seq, "pid": os.getpid(), "interval_s": self.interval, "own_cpu_s": round(t.user + t.system + t.children_user + t.children_system, 3)}, open(self.hb, "w"))

    def free_gb(self):
        try: s = os.statvfs(self.disk); return s.f_bavail * s.f_frsize / 1e9
        except OSError: return None

    def run(self):
        """Never raises: every sample is wrapped; low free disk (< min_free_gb on the volume) stops the sampler quietly (it must never be what fills the disk)."""
        t0 = time.time(); fh = None
        while True:
            t_next = time.time() + self.interval
            try:
                fg = self.free_gb()
                if fg is not None and fg < self.min_free_gb:
                    try: open(self.hb, "w").write(json.dumps({"stopped": "low disk", "free_gb": round(fg, 2)}))
                    except Exception: pass
                    break
                r, n = self.row()
                if fh is None: fh = self.open_csv(n)
                self.write(fh, r)
            except Exception: pass
            if self.stop or (self.max_s and time.time() - t0 >= self.max_s): break
            while not self.stop and time.time() < t_next: time.sleep(min(0.2, max(0.0, t_next - time.time())))
            if self.stop:   # one last row so the file ends at the stop
                try:
                    r, n = self.row()
                    if fh is not None: self.write(fh, r)
                except Exception: pass
                break
        try:
            if fh: fh.close()
        except Exception: pass
        return 0


def selftest(a):
    """Proof for a GPU box: 3 samples 1 s apart into a temp dir, with the REAL nvidia-smi. Exit 0 = GPU columns filled (or --allow-no-gpu), 2 = no GPU data."""
    import tempfile, shutil
    d = tempfile.mkdtemp(prefix="crater-profile-selftest-")
    try:
        sm = Sampler(d, 1.0, a.vllm_port, d, 2.5, "selftest"); t = time.time(); sm.run(); wall = time.time() - t
        rows = list(csv.DictReader(open(sm.path))); gp = sorted({k.split("_")[0] for k in (rows[0] if rows else {}) if k.startswith("gpu")})
        t1 = time.time(); g = read_gpus(); call_ms = (time.time() - t1) * 1000
        print(f"[selftest] rows={len(rows)} in {wall:.1f}s; nvidia-smi call {call_ms:.0f} ms; gpus={gp or 'none (nvidia-smi absent or failing)'}; vllm port {a.vllm_port}: {'reachable' if read_vllm(a.vllm_port) else 'not reachable (ok before the server starts)'}")
        for i, v in sorted(g.items()): print(f"[selftest] gpu{i}: " + ", ".join(f"{k}={x}" for k, x in zip(GPU_FIELDS, v)))
        ok = bool(rows) and (bool(gp) or a.allow_no_gpu); print("[selftest] " + ("OK" if ok else "FAIL (no GPU columns: is nvidia-smi on PATH and the driver up?)")); return 0 if ok else 2
    finally: shutil.rmtree(d, ignore_errors=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?"); p.add_argument("--selftest", action="store_true", help="3 samples with the real nvidia-smi into a temp dir, print the result, exit 0/2"); p.add_argument("--allow-no-gpu", action="store_true"); p.add_argument("--min-free-gb", type=float, default=1.0, help="stop quietly when the volume has less free space"); p.add_argument("--interval", type=float, default=float(os.environ.get("CRATER_PROFILE_INTERVAL", "10")))
    p.add_argument("--vllm-port", type=int, default=int(os.environ.get("VLLM_PORT", "8000"))); p.add_argument("--disk-path"); p.add_argument("--max-seconds", type=float)
    p.add_argument("--name", default="sampler", help="file stem under RUN_DIR/profile (a container-level sampler uses another name than a stage's)")
    a = p.parse_args(argv)
    try:
        if a.selftest: return selftest(a)
        if os.environ.get("CRATER_PROFILE", "1") == "0" or not a.run_dir: return 0
        return Sampler(a.run_dir, max(0.2, a.interval), a.vllm_port, a.disk_path, a.max_seconds, a.name, a.min_free_gb).run()
    except Exception: return 0   # profiling must never fail a run


if __name__ == "__main__":
    sys.exit(main())
