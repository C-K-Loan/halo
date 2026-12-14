"""Puts the tree root (the directory holding crater/, crater15/, crater_p1/) on sys.path and checks the pinned crater15 files."""
from __future__ import annotations
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
PINS = os.path.join(HERE, "pins.json")


class PinMismatch(RuntimeError):
    pass


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def check_pins(path: str = PINS) -> dict:
    """File hashes of the teacher-builder files this env relies on (paths relative to ROOT). Raises PinMismatch on any change or missing file."""
    pins = json.load(open(path))
    bad = []
    for rel, want in pins["files"].items():
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p) or sha(p) != want:
            bad.append(rel)
    if bad:
        raise PinMismatch(f"crater_p1 pins: changed or missing: {bad}. If the change is intended re-run `python3 -m crater_p1.make_pins` "
                          f"and re-run the crater_p1 tests (the byte-for-byte teacher-prompt test must pass).")
    return pins
