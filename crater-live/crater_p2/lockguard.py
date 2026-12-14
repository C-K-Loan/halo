"""Guard of the locked prompt. NEW FILE. check_prompt(rendered, lock_path) at the START of each stage (teacher gen, SFT build, eval, self-play env); raises SystemExit with a clear message.
Checks: lock file vs its .sha256 file (missing file or wrong hash -> refuse); head up to 'Observation:' of `rendered` == lock file head byte for byte; the lock head itself: exactly one
'Observation:', one-line intro then 'MAP:' paragraph; observation sections same set/order; no grenade / AMMO / fuse / 'of 25' / '25 rounds' anywhere; the reply wrapper is exactly \\n\\nReply:\\n."""
from __future__ import annotations
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, ".."))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from crater15 import base_wrapper as BW
from crater_p2 import lockprompt as L

FORBIDDEN = re.compile(r"(?i)grenade|\bammo\b|\bfuse\b|\bof 25\b|\b25 rounds\b")
SEC_RES = [("ROUND", re.compile(r"^ROUND \d+ of 15\. You are team [AB] \(worm [AB]1\)\. Wind: [+-]?\d+ \((?:calm|blows (?:left|right))\)\.$", re.M)),
           ("WORMS", re.compile(r"^WORMS$", re.M)), ("OBJECTS", re.compile(r"^OBJECTS$", re.M)),
           ("GROUND", re.compile(r"^GROUND HEIGHT for columns 0 to 119, ten per line:$", re.M)),
           ("HISTORY", re.compile(r"^(?:PREVIOUS ROUND|LAST \d+ ROUNDS)$", re.M)),
           ("MOVE", re.compile(r"^Your move for [AB]1 \(the enemy chooses at the same time\):$", re.M)),
           ("INSTRUCTION", re.compile(r"^Reason step by step, then give your move as \\boxed\{\.\.\.\}\.$", re.M))]


def _die(msg): raise SystemExit("PROMPT LOCK GUARD: " + msg)


def check_lock_file(lock_path: str) -> str:
    """Verify the lock file and its sha file. Returns the head (up to and incl. 'Observation:\\n')."""
    lp = os.path.abspath(lock_path)
    if not os.path.exists(lp): _die(f"lock file {lp} does not exist (create it once: python3 tools/prompt_lock.py freeze <file>)")
    sp = L.sha_path(lp)
    if not os.path.exists(sp): _die(f"sha file {sp} is missing; refusing to run without it")
    want = open(sp).read().split()[:1]
    if not want or want[0] != L.sha256_file(lp): _die(f"sha256 mismatch: {os.path.basename(lp)} is {L.sha256_file(lp)[:16]}.. but {os.path.basename(sp)} says {(want or ['<empty>'])[0][:16]}..")
    t = open(lp, "rb").read().decode("utf-8")
    if t.count(L.MARK) != 1: _die(f"lock file must hold exactly one 'Observation:' line, found {t.count(L.MARK)}")
    head = t[:t.index(L.MARK) + len(L.MARK)]
    paras = head.split("\n\n")
    if "\n" in paras[0] or not paras[0].startswith("You are playing Crater") or not paras[1].startswith("MAP:"): _die("lock head must start with a ONE-line intro followed by the 'MAP:' paragraph")
    m = FORBIDDEN.search(t)
    if m: _die(f"lock file contains forbidden word {m.group(0)!r}")
    ex = re.findall(r"^Example: (.*)$", head, re.M)
    if len(ex) > 1: _die("lock head holds more than one 'Example:' line")
    if ex:                                                # the format example must be ONE valid box in lineage (bazooka-only, tolerant) mode
        if not re.fullmatch(r"\\boxed\{[^{}]*\}", ex[0]): _die(f"the 'Example:' line must be exactly one \\boxed{{...}} box, got {ex[0]!r}")
        from crater15 import par_sim as PS, parse
        from crater_p2 import parse_tolerant as PT
        with PT.lineage_mode(), PS.rules():
            r = parse.parse_reply(PS.view(PS.Game(3000, cap=15).s, 0), ex[0], "stop", "compact")
        if r["invalid"]: _die(f"the 'Example:' box is itself an invalid move: {r['invalid']}")
    if BW.SEP != "\n\nReply:\n": _die(f"base wrapper separator is {BW.SEP!r}, expected '\\n\\nReply:\\n'")
    return head


def check_prompt(rendered: str, lock_path: str | None = None, wrapped: bool = False) -> None:
    """`rendered` = a prompt as it will be used. wrapped=True: it ends with the reply wrapper (eval/self-play text); False: bare prompt (SFT user content, builder output)."""
    lp = lock_path or L.DEFAULT_LOCK; head = check_lock_file(lp)
    t = rendered
    if wrapped:
        if not t.endswith(BW.SEP) or t.endswith(BW.SEP * 2) or t.endswith("\n" + BW.SEP): _die("prompt must end with the reply wrapper \\n\\nReply:\\n exactly once")
        t = t[:-len(BW.SEP)]
    elif t.endswith("Reply:\n") or "\nReply:" in t: _die("bare prompt already contains a 'Reply:' wrapper")
    if not t.startswith(head):
        i = next((k for k in range(min(len(t), len(head))) if t[k] != head[k]), min(len(t), len(head)))
        _die(f"head differs from the lock file at byte {i}: lock {head[max(0, i - 25):i + 25]!r} vs prompt {t[max(0, i - 25):i + 25]!r}")
    if t.count("Observation:") != 1: _die("prompt must contain exactly one 'Observation:'")
    m = FORBIDDEN.search(t)
    if m: _die(f"prompt contains forbidden text {m.group(0)!r} (grenade / AMMO / fuse / 25 rounds)")
    obs = t[len(head):]; pos = []
    for name, rx in SEC_RES:
        mm = rx.search(obs)
        if mm: pos.append((mm.start(), name))
        elif name != "HISTORY": _die(f"observation section {name} missing or malformed")
    names = [n for _, n in sorted(pos)]; want = [n for n, _ in SEC_RES if n in names]
    if names != want: _die(f"observation sections out of order: {names} (expected {want})")
    if not obs.startswith("ROUND ") or "\n\n\n" in obs or obs != obs.rstrip("\n") or any(l != l.rstrip() for l in obs.split("\n")): _die("observation has a bad start/end, a triple newline or trailing spaces")
