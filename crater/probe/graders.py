"""Pure-Python auto-graders for the Crater reasoning-transfer probe set.

Run `python3 -I graders.py` to execute the self-tests.

Every grader takes the raw model response text and the item's gold `answer`
and returns True/False (zebra returns a dict, ifeval returns a dict, see below).
Use grade(item, response) to dispatch on item["grader"].

Final-answer convention used in the probe prompts:
  * numeric / MATH: final answer in \\boxed{...}
  * mcq:            final answer as a single letter in \\boxed{X} (or "ANSWER: X")
  * exact:          "ANSWER: <text>" on the last line (or \\boxed{...})
  * countdown:      final expression in \\boxed{...}
  * zebra:          a JSON object (see prompt) in the last ```json block
  * ifeval:         the response is the whole text
"""
import ast
import json
import math
import re
from fractions import Fraction

# ----------------------------------------------------------------- extraction


def last_boxed(text):
    """Content of the last \\boxed{...} (brace-balanced), or None."""
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth, k = 0, j
    while k < len(text):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
        k += 1
    return None


def extract_final(text):
    """Final answer string: last \\boxed{}, else last 'ANSWER: x' / 'answer is x' line."""
    b = last_boxed(text)
    if b is not None:
        return b.strip()
    m = re.findall(r"(?:^|\n)\s*\**\s*(?:final\s+)?answer\s*\**\s*[:=]\s*\**\s*(.+)", text, re.I)
    if m:
        return m[-1].strip().strip("*").strip()
    m = re.findall(r"answer is[:\s]+(.+?)(?:\.\s|\.$|$)", text, re.I)
    if m:
        return m[-1].strip().strip("*").strip()
    return None


# ------------------------------------------------------------------- numeric

_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|-?\.\d+")


def parse_number(s):
    """Parse a number from a string: handles $, %, commas, units, \\frac, a/b. None if none."""
    if s is None:
        return None
    s = str(s).strip()
    s = s.replace("\\!", "").replace("\\,", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\%", "").replace("%", "")
    m = re.fullmatch(r"\s*(-?)\\[dt]?frac\{(-?\d+)\}\{(\d+)\}\s*", s)
    if m:
        v = Fraction(int(m.group(2)), int(m.group(3)))
        return float(-v if m.group(1) else v)
    m = re.fullmatch(r"\s*(-?\d+)\s*/\s*(\d+)\s*", s)
    if m and int(m.group(2)) != 0:
        return float(Fraction(int(m.group(1)), int(m.group(2))))
    nums = _NUM.findall(s)
    if not nums:
        return None
    # if the string is a bare number (possibly with a unit) take the first, else the last number
    try:
        return float(nums[0].replace(",", "")) if len(nums) == 1 or re.match(r"^\s*-?[\d,.]+\s*[A-Za-z]*\s*$", s) \
            else float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def grade_numeric(response, gold, rel_tol=1e-4, abs_tol=1e-6):
    """Final answer (boxed/ANSWER line, else last number in text) equals gold within tolerance."""
    final = extract_final(response)
    if final is None:
        nums = _NUM.findall(response)
        final = nums[-1] if nums else None
    got, want = parse_number(final), parse_number(gold)
    if got is None or want is None:
        return False
    return math.isclose(got, want, rel_tol=rel_tol, abs_tol=max(abs_tol, 0.005 * 0 + abs_tol))


# --------------------------------------------------------------------- exact


def norm_text(s):
    s = str(s).lower().strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("**", "")
    s = re.sub(r"[\s]+", " ", s)
    s = s.strip(" .,;:!\"'`$()[]{}")
    return s


def norm_math(s):
    """Light MATH-style normalisation for string-equivalence of LaTeX answers."""
    if s is None:
        return None
    s = str(s).strip()
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^}]*)\}", r"\1", s)
    for a, b in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\ ", ""),
                 ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("^\\circ", ""), ("^{\\circ}", ""),
                 ("\\$", ""), ("$", ""), ("\\%", ""), ("%", ""), ("degrees", ""), ("dfrac", "frac")]:
        s = s.replace(a, b)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)           # "x = 5" -> "5"
    s = s.replace(" ", "").rstrip(".")
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)    # 1,000 -> 1000
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    m = re.fullmatch(r"(-?)(\d+)/(\d+)", s)
    if m:
        s = f"{m.group(1)}\\frac{{{m.group(2)}}}{{{m.group(3)}}}"
    return s


def _as_number(s):
    s = norm_math(s)
    m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", s or "")
    if m and int(m.group(3)):
        v = Fraction(int(m.group(2)), int(m.group(3)))
        return float(-v if m.group(1) else v)
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def math_equiv(a, b):
    """Simple MATH equivalence: normalised string match, or equal as numbers/fractions."""
    if a is None or b is None:
        return False
    na, nb = norm_math(a), norm_math(b)
    if na == nb:
        return True
    x, y = _as_number(a), _as_number(b)
    return x is not None and y is not None and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def grade_exact(response, gold, math_mode=False):
    """Exact match of the extracted final answer after normalisation.

    For comma lists ("knave, knight") order-sensitive match after normalising items.
    math_mode=True uses LaTeX-aware equivalence (for MATH \\boxed answers).
    """
    final = extract_final(response)
    if final is None:
        return False
    if math_mode:
        return math_equiv(final, gold)
    if "," in str(gold):
        g = [norm_text(x) for x in str(gold).split(",")]
        f = [norm_text(x) for x in final.split(",")]
        return g == f
    return norm_text(final) == norm_text(gold)


# ----------------------------------------------------------------------- mcq


def grade_mcq(response, gold):
    """Gold is a letter A-J. Extract the final letter from boxed/ANSWER line, tolerating '(B)', 'B)', 'B. text'."""
    final = extract_final(response)
    cand = None
    if final is not None:
        m = re.match(r"^\W*\(?([A-Ja-j])\)?(?:\W|$)", final)
        if m:
            cand = m.group(1)
        else:
            m = re.search(r"\(([A-J])\)", final)
            cand = m.group(1) if m else None
    if cand is None:
        m = re.findall(r"(?:answer|option|choice)\s*(?:is|:)?\s*\W*\(?([A-J])\)?\b", response, re.I)
        cand = m[-1] if m else None
    return cand is not None and cand.upper() == str(gold).strip().strip("()").upper()


# ----------------------------------------------------------------- countdown


def _safe_eval(expr, allowed_numbers):
    """Evaluate +-*/() integer expression exactly with Fractions; return (value, used_numbers) or None."""
    expr = expr.replace("×", "*").replace("÷", "/").replace("x", "*") if re.search(r"\d\s*x\s*\d", expr) else \
        expr.replace("×", "*").replace("÷", "/")
    expr = expr.split("=")[0].strip()
    if not re.fullmatch(r"[\d\s+\-*/()]+", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    used = []

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            used.append(n.value)
            return Fraction(n.value)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError("bad node")

    try:
        return ev(tree), used
    except (ValueError, ZeroDivisionError):
        return None


def grade_countdown(response, numbers, target):
    """Expression in \\boxed{} uses each given number at most once and evaluates to target."""
    final = extract_final(response)
    if final is None:
        return False
    r = _safe_eval(final, numbers)
    if r is None:
        return False
    val, used = r
    pool = list(numbers)
    for u in used:
        if u in pool:
            pool.remove(u)
        else:
            return False
    return val == Fraction(target)


# --------------------------------------------------------------------- zebra


def parse_json_block(response):
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.S)
    cands = blocks[::-1] + [response[response.find("{"):response.rfind("}") + 1]]
    for c in cands:
        try:
            return json.loads(c)
        except (ValueError, TypeError):
            continue
    return None


def grade_zebra(response, gold):
    """gold: {"header":[...], "rows":[[...],...]} (ZebraLogic solution). Model answer: JSON
    {"solution": {"House 1": {"Name": "...", ...}, ...}} or {"header":..,"rows":..}.
    Returns {"puzzle_correct": bool, "cell_acc": float}. Case-insensitive cell compare."""
    got = parse_json_block(response)
    header, rows = gold["header"], gold["rows"]
    total = len(rows) * (len(header) - 1)
    if not isinstance(got, dict):
        return {"puzzle_correct": False, "cell_acc": 0.0}
    table = {}  # (house index str, attr) -> value
    sol = got.get("solution", got)
    if "rows" in sol and "header" in sol:
        for r in sol["rows"]:
            for h, v in zip(sol["header"][1:], r[1:]):
                table[(str(r[0]), h.lower())] = str(v).lower().strip()
    else:
        for k, d in sol.items():
            idx = re.sub(r"\D", "", str(k))
            if isinstance(d, dict):
                for h, v in d.items():
                    table[(idx, h.lower())] = str(v).lower().strip()
    ok = 0
    for r in rows:
        for h, v in zip(header[1:], r[1:]):
            if table.get((str(r[0]), h.lower())) == str(v).lower().strip():
                ok += 1
    return {"puzzle_correct": ok == total, "cell_acc": ok / total if total else 0.0}


# -------------------------------------------------------------------- ifeval
# Light reimplementation of the 25 IFEval checkers (loose-ish, strict semantics where simple).
# The OFFICIAL checker is google-research/instruction_following_eval
# (pip: `lm-eval[ifeval]` which pulls langdetect, nltk, immutabledict; or vendor the
#  google-research repo).  Use it for any reported number; this is a smoke-level substitute.
# response_language needs langdetect; here it returns None (= not checkable) unless langdetect is installed.


def _words(t):
    return re.findall(r"\b\w+\b", t)


def _rel(rel, n, k):
    return n >= k if rel == "at least" else n < k


def _sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]


def check_ifeval_one(iid, kw, resp, prompt=""):
    kw = kw or {}
    r = resp
    if iid == "punctuation:no_comma":
        return "," not in r
    if iid == "change_case:english_capital":
        return r.isupper()
    if iid == "change_case:english_lowercase":
        return r.islower()
    if iid == "change_case:capital_word_frequency":
        n = sum(1 for w in re.findall(r"\b[\w'-]+\b", r) if w.isupper())
        return _rel(kw["capital_relation"], n, kw["capital_frequency"])
    if iid == "combination:repeat_prompt":
        return r.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())
    if iid == "combination:two_responses":
        parts = [p for p in r.split("******")]
        parts = [p for i, p in enumerate(parts) if p.strip() or 0 < i < len(parts) - 1]
        return len(parts) == 2 and all(p.strip() for p in parts) and parts[0].strip() != parts[1].strip()
    if iid == "detectable_content:number_placeholders":
        return len(re.findall(r"\[.*?\]", r)) >= kw["num_placeholders"]
    if iid == "detectable_content:postscript":
        marker = kw["postscript_marker"]
        pat = r"\s*p\.\s?p\.\s?s.*$" if marker == "P.P.S" else r"\s*p\.\s?s\..*$" if marker == "P.S." else \
            r"\s*" + re.escape(marker.lower()) + r".*$"
        return bool(re.findall(pat, r.lower(), re.M))
    if iid == "detectable_format:constrained_response":
        return any(f"My answer is {w}." in r for w in ("yes", "no", "maybe"))
    if iid == "detectable_format:json_format":
        v = r.strip().removeprefix("```json").removeprefix("```JSON").removeprefix("```Json").removeprefix("```")
        v = v.removesuffix("```").strip()
        try:
            json.loads(v)
            return True
        except ValueError:
            return False
    if iid == "detectable_format:multiple_sections":
        secs = re.split(r"\s?" + re.escape(kw["section_spliter"]) + r"\s?\d+\s?", r)
        return len(secs) - 1 >= kw["num_sections"]
    if iid == "detectable_format:number_bullet_lists":
        b1 = re.findall(r"^\s*\*[^\*].*$", r, re.M)
        b2 = re.findall(r"^\s*-.*$", r, re.M)
        return len(b1) + len(b2) == kw["num_bullets"]
    if iid == "detectable_format:number_highlighted_sections":
        n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip())
        n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip())
        return n >= kw["num_highlights"]
    if iid == "detectable_format:title":
        return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))
    if iid == "keywords:existence":
        return all(re.search(k, r, re.I) for k in kw["keywords"])
    if iid == "keywords:forbidden_words":
        return not any(re.search(r"\b" + re.escape(w) + r"\b", r, re.I) for w in kw["forbidden_words"])
    if iid == "keywords:frequency":
        return _rel(kw["relation"], len(re.findall(re.escape(kw["keyword"]), r, re.I)), kw["frequency"])
    if iid == "keywords:letter_frequency":
        n = r.lower().count(kw["letter"].lower())
        return _rel(kw["let_relation"], n, kw["let_frequency"])
    if iid == "language:response_language":
        try:
            import langdetect  # noqa
            return langdetect.detect(r) == kw["language"]
        except Exception:
            return None
    if iid == "length_constraints:nth_paragraph_first_word":
        paras = re.split(r"\n\n", r)
        paras = [p for p in paras if p.strip()] if False else paras
        if len(paras) != kw["num_paragraphs"] or kw["nth_paragraph"] > len(paras):
            return False
        p = paras[kw["nth_paragraph"] - 1].strip()
        if not p:
            return False
        first = p.split()[0].strip().lstrip("'\"").rstrip(".,!?;:'\"").lower()
        return first == kw["first_word"].lower()
    if iid == "length_constraints:number_paragraphs":
        paras = re.split(r"\s?\*\*\*\s?", r)
        n = len(paras)
        for i, p in enumerate(paras):
            if not p.strip():
                if i in (0, len(paras) - 1):
                    n -= 1
                else:
                    return False
        return n == kw["num_paragraphs"]
    if iid == "length_constraints:number_sentences":
        return _rel(kw["relation"], len(_sentences(r)), kw["num_sentences"])
    if iid == "length_constraints:number_words":
        return _rel(kw["relation"], len(_words(r)), kw["num_words"])
    if iid == "startend:end_checker":
        return r.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if iid == "startend:quotation":
        v = r.strip()
        return len(v) > 1 and v[0] == '"' and v[-1] == '"'
    raise KeyError(iid)


def grade_ifeval(response, instruction_id_list, kwargs_list, prompt=""):
    """Returns {"per_instruction": [True/False/None...], "all": bool|None}. None = not checkable here."""
    res = [check_ifeval_one(i, k, response, prompt) for i, k in zip(instruction_id_list, kwargs_list)]
    known = [x for x in res if x is not None]
    return {"per_instruction": res, "all": (all(known) if len(known) == len(res) else None)}


# ------------------------------------------------------------------ dispatch


def grade(item, response):
    """item: a probe_mid_far.jsonl row. Returns a bool (or dict for zebra/ifeval)."""
    g = item["grader"]
    meta = item.get("meta") or {}
    if g == "numeric":
        return grade_numeric(response, item["answer"])
    if g == "exact":
        return grade_exact(response, item["answer"], math_mode=bool(meta.get("math_mode")))
    if g == "mcq":
        return grade_mcq(response, item["answer"])
    if g == "countdown":
        return grade_countdown(response, meta["numbers"], meta["target"])
    if g == "zebra":
        return grade_zebra(response, item["answer"])
    if g == "ifeval":
        return grade_ifeval(response, meta["instruction_id_list"], meta["kwargs"], item["prompt"])
    raise KeyError(g)


# ----------------------------------------------------------------- self-test


def _selftest():
    # extraction
    assert last_boxed("so \\boxed{\\frac{1}{2}} done") == "\\frac{1}{2}"
    assert last_boxed("a \\boxed{1} b \\boxed{x^{2}}") == "x^{2}"
    # numeric
    assert grade_numeric("so total \\boxed{1,234}", "1234")
    assert grade_numeric("The answer is $42.", "42")
    assert grade_numeric("...\\boxed{\\frac{3}{4}}", "0.75")
    assert grade_numeric("so 20%. #### nothing, final \\boxed{20\\%}", "20")
    assert grade_numeric("\\boxed{32.5}", "32.5")
    assert not grade_numeric("\\boxed{41}", "42")
    assert not grade_numeric("no idea", "42")
    # math / exact
    assert grade_exact("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}", math_mode=True)
    assert grade_exact("\\boxed{x = 5}", "5", math_mode=True)
    assert grade_exact("\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)", math_mode=True)
    assert grade_exact("\\boxed{0.5}", "\\frac{1}{2}", math_mode=True)
    assert not grade_exact("\\boxed{3}", "4", math_mode=True)
    assert grade_exact("blah\nANSWER: knave, knight", "knave,knight")
    assert not grade_exact("ANSWER: knight, knave", "knave,knight")
    assert grade_exact("ANSWER: No.", "no")
    # mcq
    assert grade_mcq("thus \\boxed{B}", "B")
    assert grade_mcq("ANSWER: (C)", "C")
    assert grade_mcq("The answer is (D)", "D")
    assert grade_mcq("\\boxed{\\text{(A)}}", "A")
    assert not grade_mcq("\\boxed{B}", "C")
    assert not grade_mcq("I do not know", "C")
    # countdown
    assert grade_countdown("\\boxed{(25-5)*3+1}", [25, 5, 3, 1], 61)
    assert not grade_countdown("\\boxed{25+5+5+1}", [25, 5, 3, 1], 36)     # reuses 5
    assert not grade_countdown("\\boxed{25+5}", [25, 5, 3, 1], 31)          # wrong value
    assert grade_countdown("\\boxed{8/(3-8/3)}", [8, 3, 8, 3], 24)          # exact fractions
    assert not grade_countdown("\\boxed{__import__('os')}", [1], 1)
    # zebra
    gold = {"header": ["House", "Name", "Pet"], "rows": [["1", "Bob", "dog"], ["2", "Eve", "cat"]]}
    ok = '```json\n{"solution": {"House 1": {"Name": "Bob", "Pet": "Dog"}, "House 2": {"Name": "Eve", "Pet": "cat"}}}\n```'
    bad = '```json\n{"solution": {"House 1": {"Name": "Bob", "Pet": "cat"}, "House 2": {"Name": "Eve", "Pet": "cat"}}}\n```'
    assert grade_zebra(ok, gold) == {"puzzle_correct": True, "cell_acc": 1.0}
    g = grade_zebra(bad, gold)
    assert not g["puzzle_correct"] and g["cell_acc"] == 0.75
    assert grade_zebra("nonsense", gold)["cell_acc"] == 0.0
    # ifeval
    assert check_ifeval_one("punctuation:no_comma", {}, "no commas here.")
    assert not check_ifeval_one("punctuation:no_comma", {}, "a, b")
    assert check_ifeval_one("length_constraints:number_words", {"relation": "at least", "num_words": 3}, "one two three")
    assert not check_ifeval_one("length_constraints:number_words", {"relation": "less than", "num_words": 3}, "one two three")
    assert check_ifeval_one("startend:quotation", {}, '"hi"')
    assert check_ifeval_one("change_case:english_lowercase", {}, "all lower")
    assert check_ifeval_one("detectable_format:title", {}, "<<My Title>>\nbody")
    assert check_ifeval_one("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* a\n* b")
    assert check_ifeval_one("startend:end_checker", {"end_phrase": "Is there anything else?"}, "x. Is there anything else?")
    assert check_ifeval_one("keywords:letter_frequency", {"let_relation": "less than", "letter": "t", "let_frequency": 2}, "a b")
    assert check_ifeval_one("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "one\n***\ntwo")
    assert grade_ifeval("hello", ["punctuation:no_comma"], [{}])["all"] is True
    # dispatch
    item = {"grader": "mcq", "answer": "A"}
    assert grade(item, "\\boxed{A}") is True
    print("graders.py self-test: all OK")


if __name__ == "__main__":
    _selftest()
