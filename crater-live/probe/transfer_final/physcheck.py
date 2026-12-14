"""Physics-answer scorer for transfer-final part B (numeric with tolerance, multiple choice incl. multi-letter). Built on transfer_v3/mathcheck.py (boxed extraction, latex normalisation).
Only the content of \\boxed{} counts (SPIRAL rule). Numeric: the box may carry units or '3.75 \\times 10^{4}'; the LEADING number is graded, units are ignored (a stated deviation: no unit checking).
Tolerance per item: pass if |pred-gold| <= max(tol_abs, tol_rel*|gold|). Multiple choice: the SET of letters in the box must equal the gold set."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "transfer_v3"))
import mathcheck
_NUM = re.compile(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(?:(?:\*|x|X|\\times|×)\s*10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?)?")

def to_number(s):
    """float from a boxed/gold string, or None. Handles latex fractions/sqrt/pi (mathcheck.value), '3.75 \\times 10^{4}', and trailing units."""
    if s is None: return None
    t = str(s).strip()
    t = re.sub(r"^\$+|\$+$", "", t).strip(); t = re.sub(r"\\boxed\{(.*)\}", r"\1", t)
    if re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", t.replace(",", "").strip()): return float(t.replace(",", ""))   # plain / scientific notation first (mathcheck.value would read the e of 3e+16 as Euler's e)
    v = mathcheck.value(t)
    if v is not None: return v
    n = mathcheck.norm(t).replace(" ", "")
    n = n.replace("\\times", "*").replace("×", "*")
    m = _NUM.match(n.replace("*", "x") if re.search(r"\d\*10\^", n) else n)
    if m:
        v = float(m.group(1)); return v * 10 ** int(m.group(2)) if m.group(2) else v
    return None

def letters(s):
    if s is None: return None
    t = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", str(s)); t = re.sub(r"[\s,;()\[\]{}.$\\]|and", "", t)
    return set(t.upper()) if t and re.fullmatch(r"[A-Ja-j]+", t) else None

def score(item, reply):
    b = mathcheck.boxed(reply)
    if b is None: return 0.0
    if item["grader"] == "phys_mcq":
        got = letters(b); return float(got is not None and got == set(str(item["answer"]).upper()))
    if item["grader"] == "phys_numeric":
        p, g = to_number(b), float(item["answer"])
        if p is None: return 0.0
        return float(abs(p - g) <= max(item.get("tol_abs", 0.0), item.get("tol_rel", 0.0) * abs(g)) + 1e-12)
    raise KeyError(item["grader"])
