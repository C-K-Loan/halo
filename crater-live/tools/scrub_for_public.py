#!/usr/bin/env python3
"""Scrub check before a public Hugging Face upload. CPU only, read-only, no network.
Usage: scrub_for_public.py PATH [PATH...]   exit 0 = clean, 1 = findings (printed as file:line:kind, matched text NOT echoed for tokens)."""
import os, re, sys
PATTERNS = [("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}")),
            ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
            ("sk_token", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
            ("home_path", re.compile(r"/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+")),
            ("ckl_marker", re.compile(r"\bckl[a-z]?\b", re.I)),
            ("gpqa_marker", re.compile(r"gpqa", re.I))]
SECRET = {"hf_token", "sk_token"}
def scan_text(text, name="<text>"):
    hits = []
    for n, line in enumerate(text.split("\n"), 1):
        for kind, rx in PATTERNS:
            if rx.search(line): hits.append((name, n, kind))
    return hits
def scan_path(p):
    hits = []
    for root, _, files in os.walk(p) if os.path.isdir(p) else [(os.path.dirname(p), [], [os.path.basename(p)])]:
        for f in files:
            fp = os.path.join(root, f)
            hits += scan_text(f, fp + " (filename)") if re.search(r"gpqa|\.env$|id_rsa", f, re.I) else []
            try:
                if os.path.getsize(fp) > 200_000_000: continue
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh: hits += scan_text(fh.read(), fp)
            except OSError: pass
    return hits
def main(argv):
    hits = [h for p in argv for h in scan_path(p)]
    for f, n, k in hits: print("%s:%d:%s" % (f, n, k))
    print("FOUND %d" % len(hits) if hits else "CLEAN"); return 1 if hits else 0
if __name__ == "__main__": sys.exit(main(sys.argv[1:]))
