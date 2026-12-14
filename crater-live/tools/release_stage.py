#!/usr/bin/env python3
"""Release a manual queue stage e.g. T6_question: adds it to AUTHORISED `stages` and sets its `max_hours` (the existing AUTHORISED mechanism, atomically). Then re-run the SAME queue command.
  python3 tools/release_stage.py --workdir W --stage T6_question --max-hours 12 [--auth FILE]"""
import argparse, json, os, sys
a = argparse.ArgumentParser(); a.add_argument("--workdir", required=True); a.add_argument("--stage", required=True); a.add_argument("--max-hours", type=float, required=True); a.add_argument("--auth")
o = a.parse_args(); p = o.auth or os.path.join(o.workdir, "AUTHORISED")
d = json.load(open(p))
if o.stage not in d["stages"]: d["stages"].append(o.stage)
d["max_hours"][o.stage] = o.max_hours
tmp = p + ".tmp"; json.dump(d, open(tmp, "w"), indent=1); os.replace(tmp, p)
print(f"released {o.stage} (max_hours {o.max_hours}) in {p}: re-run the same queue command")
