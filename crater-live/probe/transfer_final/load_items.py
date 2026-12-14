"""Rebuild the transfer-final item files from the public ids + pinned sources (the public repo ships ids, never the plaintext of takedown-affected sets).
  python load_items.py A       re-fetches/reads the pinned sources, rebuilds items_A.jsonl, and checks the ids match ids_A.json exactly (and sha256 of the sources)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
def check_sources():
    src = json.load(open(os.path.join(HERE, "sources_A.json")))["sources"]; import hashlib
    for name, s in src.items():
        p = os.path.join(HERE, s["local"]); got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
        if got != s["sha256"]: raise SystemExit(f"source {name}: sha256 mismatch or missing ({p}); run ../transfer_v3/fetch.py / build_A.py")
def rebuild_A():
    check_sources(); import build_A
    items, _ = build_A.build(); want = json.load(open(os.path.join(HERE, "ids_A.json")))["ids"]
    got = {}
    for i in items: got.setdefault(i["source"], []).append(i["id"])
    if got != want: raise SystemExit("rebuilt ids differ from ids_A.json")
    with open(os.path.join(HERE, "items_A.jsonl"), "w") as f:
        for i in items: f.write(json.dumps(i) + "\n")
    print("items_A.jsonl rebuilt:", len(items))
def rebuild_B():
    import hashlib, build_B
    for name, s in json.load(open(os.path.join(HERE, "sources_B.json")))["sources"].items():
        p = os.path.join(HERE, s["local"])
        if not os.path.exists(p) or hashlib.sha256(open(p, "rb").read()).hexdigest() != s["sha256"]: raise SystemExit(f"source {name}: sha256 mismatch or missing ({p}); fetch the pinned file (repo@commit in sources_B.json)")
    items, _, _ = build_B.build(); want = json.load(open(os.path.join(HERE, "ids_B.json")))["ids"]
    got = {}
    for i in items: got.setdefault(i["source"], []).append(i["id"])
    if got != want: raise SystemExit("rebuilt ids differ from ids_B.json")
    with open(os.path.join(HERE, "items_B.jsonl"), "w") as f:
        for i in items: f.write(json.dumps(i) + "\n")
    print("items_B.jsonl rebuilt:", len(items))
if __name__ == "__main__":
    {"A": rebuild_A, "B": rebuild_B}.get((sys.argv[1:] or [""])[0], lambda: sys.exit(__doc__))()
