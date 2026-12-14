"""Base-run gate for T3 ('one base run per model size before freezing T3'). CPU only; the GPU run is done by halo-train-dev in a gap.

  1. run the 30 T3 items (k=4) on the BASE model of one size, once:
       python3 probe/transfer_v3/run_transfer.py --url http://localhost:30000 --mode t3 --models <base-model-name> --out-prefix gate-
     (writes probe/transfer_v3/results/gate-<model>-t3.json; 120 generations, cap 1024 tokens each; ~minutes on the 0.6B / 4B server)
  2. decide per source:
       python3 probe/transfer_v3/gate.py probe/transfer_v3/results/gate-<model>-t3.json --size 0.6b
     A source is DROPPED for that size when its mean pass is 0 (floor: unreadable) or >= 0.95 (ceiling), with at least 3 items.  The slots are refilled from the
     remaining sources with the same seed rule (generate.py --exclude ...), written to items_<size>.jsonl and tagged like the rest (tag_v3.py on the new items).
     ONE round only: the refilled items are not re-gated (stated in the README), so the gate cannot be iterated until it likes the numbers.
  Expected: AIME24 sits at 0 for the 0.6B; GSM8K may sit high for the 4B."""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR, CEIL, MIN_ITEMS = 0.0, 0.95, 3


def decide(res):
    by = {}
    items = {i["id"]: i for i in map(json.loads, open(os.path.join(HERE, "items.jsonl")))}
    for r in res["rows"]:
        if r["tier"] == "T3":
            by.setdefault(items[r["id"]]["source"], []).append(r["pass"])
    out = {}
    for s, v in sorted(by.items()):
        m = sum(v) / len(v)
        out[s] = {"items": len(v), "mean_pass": round(m, 3), "drop": len(v) >= MIN_ITEMS and (m <= FLOOR or m >= CEIL),
                  "why": "floor (0)" if m <= FLOOR else "ceiling (>= 0.95)" if m >= CEIL else "readable"}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("result"); ap.add_argument("--size", required=True)
    a = ap.parse_args()
    d = decide(json.load(open(a.result)))
    drop = [s for s, x in d.items() if x["drop"]]
    print(json.dumps(d, indent=1))
    if drop:
        out = os.path.join(HERE, f"items_{a.size}.jsonl")
        subprocess.run([sys.executable, os.path.join(HERE, "generate.py"), "--exclude", *drop, "--out", out], check=True)
        print("dropped", drop, "-> refilled item file", out, "(tag the new items with tag_v3.py before use)")
    else:
        print("no source at floor or ceiling: T3 stays as is for this size")


if __name__ == "__main__":
    main()
