#!/usr/bin/env python3
"""Prompt lock tool. NEW FILE.
  freeze <file> [--dest crater_p2/PROMPT_LOCK.txt]   copy <file> to PROMPT_LOCK.txt + write PROMPT_LOCK.sha256 ; REFUSES to overwrite either; <file> must pass the lock-file checks
  sha <file>                                          write <file minus .txt>.sha256 next to a lock-like file (used for the stand-in PROMPT_LOCK.candidate.txt); refuses to overwrite
  verify [--lock path]                                run the guard's lock-file check, print the sha256"""
import argparse, os, shutil, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, ROOT)
from crater_p2 import lockprompt as L, lockguard as G

def write_sha(path):
    sp = L.sha_path(path)
    if os.path.exists(sp): raise SystemExit(f"REFUSED: {sp} exists")
    open(sp, "w").write(f"{L.sha256_file(path)}  {os.path.basename(path)}\n"); print("wrote", sp); return sp

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("freeze"); f.add_argument("file"); f.add_argument("--dest", default=L.DEFAULT_LOCK)
    s = sp.add_parser("sha"); s.add_argument("file"); v = sp.add_parser("verify"); v.add_argument("--lock", default=L.DEFAULT_LOCK); a = ap.parse_args()
    if a.cmd == "freeze":
        dest = os.path.abspath(a.dest)
        for p in (dest, L.sha_path(dest)):
            if os.path.exists(p): raise SystemExit(f"REFUSED: {p} already exists; the lock is written once")
        tmp = dest + ".tmp"; shutil.copyfile(a.file, tmp); open(L.sha_path(tmp), "w").write(f"{L.sha256_file(tmp)}  {os.path.basename(dest)}\n")
        try: G.check_lock_file(tmp)        # same checks as every stage will run (content + sha); path-independent
        except SystemExit:
            os.remove(tmp); os.remove(L.sha_path(tmp)); raise
        os.replace(tmp, dest); os.replace(L.sha_path(tmp), L.sha_path(dest)); print("frozen", dest, L.sha256_file(dest))
    elif a.cmd == "sha": write_sha(os.path.abspath(a.file))
    else: G.check_lock_file(a.lock); print("OK", a.lock, L.sha256_file(a.lock))
main()
