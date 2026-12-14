"""Boxed-answer extraction + robust math equivalence for transfer-v3 T3 (SPIRAL-style scoring). Pure python, no network, no sympy.

    boxed(reply)            content of the last \\boxed{...} (graders.last_boxed), else None
    equiv(pred, gold)       True if the two answer strings are the same up to LaTeX normalisation, numeric value (fractions, sqrt, pi, powers,
                            percent, units), or element-wise for tuples / intervals / lists
    choice(reply, gold)     multiple choice: the boxed letter (tolerates '(B)', 'B.', '\\text{B}') equals the gold letter
Only the content of \\boxed{} counts (no last-number fallback), as in SPIRAL; a reply without a box scores 0."""
import ast
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import graders

UNITS = r"(?:degrees?|deg|cm|mm|km|m|meters?|units?|square units|sq\.? units|inches|inch|feet|foot|ft|miles?|hours?|minutes?|seconds?|cents?|dollars?|percent|mph|days?|years?)"


def boxed(reply):
    return graders.last_boxed(reply) if isinstance(reply, str) else None


def norm(s):
    s = str(s).strip()
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    s = re.sub(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{\s*([^{}]*)\}", r" \1 ", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\:", ""), ("\\ ", " "), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
                 ("^\\circ", ""), ("^{\\circ}", ""), ("\\circ", ""), ("\\$", ""), ("$", ""), ("\\%", ""), ("%", ""), ("\\cdot", "*"), ("\\times", "*"),
                 ("\\le", "<="), ("\\ge", ">="), ("\\infty", "inf"), ("\\dots", "..."), ("\\ldots", "...")]:
        s = s.replace(a, b)
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s)
    s = re.sub(rf"(?<=[\d}}])\s*{UNITS}(?:\^\{{?\d\}}?)?\s*$", "", s.strip(), flags=re.I)
    s = re.sub(r"^\s*[a-zA-Z]\s*=\s*", "", s)                     # x = 5 -> 5
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)                 # 1,000 -> 1000 (repeat for millions)
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
    return s.strip().rstrip(".").strip()


def _latex_to_py(s):
    t = s
    for _ in range(6):
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", t)
        t = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]*)\}", r"((\2)**(1/\1))", t)
        t = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("^", "**").replace("{", "(").replace("}", ")").replace(" ", "")
    t = re.sub(r"(\d|\))(?=[a-z(])", r"\1*", t)                  # 3sqrt(2) -> 3*sqrt(2), 2(3) -> 2*(3)
    t = re.sub(r"(?<=\))(?=\d)", "*", t)
    return t


_OK = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Call, ast.Name, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd)


def value(s):
    """Numeric value of a plain answer (integer, decimal, fraction, sqrt/pi expression) or None."""
    plain = norm(s).replace(" ", "")
    if re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", plain):          # plain number incl. scientific notation: parse it as such ('3e+16' is not 3*e)
        return float(plain)
    t = _latex_to_py(norm(s))
    if not t or len(t) > 80 or not re.fullmatch(r"[0-9a-z+\-*/().]*", t):
        return None
    try:
        tree = ast.parse(t, mode="eval")
        for n in ast.walk(tree):
            if not isinstance(n, _OK) or (isinstance(n, ast.Name) and n.id not in ("pi", "sqrt", "e")) or (isinstance(n, ast.Call) and not (isinstance(n.func, ast.Name) and n.func.id == "sqrt")):
                return None
        v = eval(compile(tree, "<a>", "eval"), {"__builtins__": {}}, {"pi": math.pi, "sqrt": math.sqrt, "e": math.e})
        v = float(v)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur); cur = ""
        else:
            cur += ch
    out.append(cur)
    return [x.strip() for x in out]


def _same_atom(a, b):
    na, nb = norm(a), norm(b)
    if na.replace(" ", "").lower() == nb.replace(" ", "").lower():
        return True
    x, y = value(a), value(b)
    return x is not None and y is not None and math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9)


def equiv(pred, gold):
    if pred is None or gold is None:
        return False
    if _same_atom(pred, gold):
        return True
    p, g = norm(pred), norm(gold)
    if (p[:1] in "([" and p[-1:] in ")]") and (g[:1] in "([" and g[-1:] in ")]") and p[0] == g[0] and p[-1] == g[-1]:
        a, b = _split_top(p[1:-1]), _split_top(g[1:-1])
        return len(a) == len(b) and all(_same_atom(x, y) for x, y in zip(a, b))
    if "," in g and "," in p and "(" not in g:                       # unordered-looking lists: compare in order
        a, b = _split_top(p), _split_top(g)
        return len(a) == len(b) and all(_same_atom(x, y) for x, y in zip(a, b))
    return False


def choice(reply, gold):
    b = boxed(reply)
    if b is None:
        return False
    m = re.match(r"^\W*\(?([A-Ja-j])\)?(?:\W|$)", norm(b))
    return bool(m) and m.group(1).upper() == str(gold).strip().upper()


def score(item, reply):
    """T3 item scorer: 1.0/0.0."""
    if item["grader"] == "math_equiv":
        return float(equiv(boxed(reply), item["answer"]))
    if item["grader"] == "mcq_boxed":
        return float(choice(reply, item["answer"]))
    raise KeyError(item["grader"])
