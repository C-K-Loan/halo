#!/usr/bin/env python3
"""BUILD-TIME tool (not part of the crater_q package): writes the vendored engine files crater_q/_sim.py, _par.py, _parse.py from the SOURCE files
crater/sim.py, crater15/par_sim.py, crater15/parse.py. Every edit is an explicit (old, new) replacement that must match exactly once, so a source change makes this
script fail loudly instead of silently vendoring something else. Run: python3 crater_q_build/vendor_engine.py   (CPU only)."""
import hashlib, os, re, sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "crater_q")


def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rd(rel): return open(os.path.join(ROOT, rel)).read()


def sub(text, old, new, count=1):
    assert text.count(old) == count, (old[:60], text.count(old))
    return text.replace(old, new)


def top_block(text, start):
    """Text from the top-level line that starts with `start` up to (not including) the next top-level def/class/decorator/section comment/constant."""
    lines = text.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = i + 1
    while j < len(lines) and not re.match(r"(def |class |@|# ----|[A-Za-z_]+ = |[A-Z_]+ *=)", lines[j]): j += 1
    return "\n".join(lines[i:j]).rstrip() + "\n"


def header(name, srcs, edits):
    s = "\n".join(f"#   {p}  sha256={sha(os.path.join(ROOT, p))}" for p in srcs)
    e = "\n".join(f"#   - {x}" for x in edits)
    return (f'"""VENDORED COPY (crater_q): {name}. Do NOT edit by hand: regenerate with crater_q_build/vendor_engine.py. assert_engine_ok() refuses a modified copy.\n'
            f'Original authors/code: the Crater project (crater/sim.py, crater15/par_sim.py, crater15/parse.py); logic copied verbatim except the listed edits.\n'
            f'Sources:\n{s}\nEdits:\n{e}\n"""\n').replace("\n#", "\n")


# ---------------------------------------------------------------- _sim.py
def make_sim():
    src = rd("crater/sim.py")
    consts = src[src.index("W = 120"):src.index("@dataclass\nclass Worm")]
    consts = sub(consts, "MOVE_MAX = 6 ", "MOVE_MAX = 12 ")
    consts = sub(consts, 'JUMPS = {"jump": (4, 5), "flip": (2, 9)}   # name -> (columns travelled, height it can clear)',
                 'JUMPS = {"jump": (8, 9)}   # Crater 1.5 rules baked in (par_sim.rules()): one long jump, 8 columns, clears 9')
    consts = consts[:consts.index("MAP_KINDS = ")]            # map generator constants dropped: scenes carry their heights
    cls = src[src.index("@dataclass\nclass Worm"):src.index("def wind_for")]
    cls = sub(cls, "    wind_acc: float | None = None\n", "    wind_acc: float | None = None\n    wind_fixed: int | None = None   # crater_q: the scene's wind of this round (None = derive from seed and turn)\n")
    cls = sub(cls, "        return wind_for(self.seed, self.turn)", "        return self.wind_fixed if self.wind_fixed is not None else wind_for(self.seed, self.turn)")
    cls = sub(cls, "[f[:] for f in self.fires], self.kind, self.vscale, self.wind_acc)", "[f[:] for f in self.fires], self.kind, self.vscale, self.wind_acc, self.wind_fixed)")
    a, b = cls.index("    def to_dict"), len(cls)
    cls = cls[:a].rstrip() + "\n\n\n"                      # to_dict / from_dict dropped (they would lose wind_fixed)
    wind = ('def wind_round(seed: int, rnd: int) -> int:\n    return random.Random(seed * 1000003 + rnd * 7919 + 17).randint(-10, 10)\n\n\n'
            'def wind_for(seed: int, turn: int) -> int:\n    """Crater 1.5: one wind per round, master turn = 2 x round (par_sim.rules() patch baked in)."""\n    return wind_round(seed, turn // 2)\n\n\n'
            + top_block(src, "def crate_drop") + "\n\n")
    phys = src[src.index("def launch_velocity"):src.index("def _blast")]
    mt = top_block(src, "def _mines_tripped")
    walkjump = src[src.index("def walk(state"):src.index("def beetle_path")]
    eot = top_block(src, "def _end_of_turn")
    val = src[src.index("JUMP_CHOICES = tuple"):]
    body = consts + "\n" + cls + wind + phys + "\n" + mt + "\n\n" + walkjump + eot + "\n\n" + val
    imports = "from __future__ import annotations\n\nimport math\nimport random\nfrom dataclasses import dataclass, field\n\n"
    h = header("the Crater simulator (sim.py)", ["crater/sim.py"], [
        "MOVE_MAX 6 -> 12 and JUMPS = one jump (8, 9): the Crater 1.5 rules that par_sim.rules() patches at runtime are baked in (no runtime patching, thread safe)",
        "State gets wind_fixed (the scene's wind); wind_for(seed, turn) = wind_round(seed, turn // 2) as under rules(); State.to_dict/from_dict dropped",
        "map generator (new_match, _terrain), explode/_blast/_trip, beetle/airstrike/punch/teleport/cluster code and apply_action dropped (unused by the question families)"])
    return h + imports + body


# ---------------------------------------------------------------- _par.py
def make_par():
    src = rd("crater15/par_sim.py")
    i = src.index("WALK, JUMP_D, JUMP_C = 12, 8, 9")
    body = src[i:]
    body = body[:body.index("def new_game")] + body[body.index("def view"):body.index("class Game:")]
    body = sub(body, "ORIG_WIND = sim.wind_for   # the unpatched function, taken at import\n_depth = 0\n_saved = None\n", "")
    r0 = body.index("@contextlib.contextmanager")
    r1 = body.index("def wind_of")
    body = body[:r0] + ('@contextlib.contextmanager\ndef rules():\n    """No-op (the Crater 1.5 rules are baked into _sim); kept so resolve_round reads like the original."""\n    yield\n\n\n') + body[r1:]
    body = sub(body, "    return ORIG_WIND(seed, rnd)", "    return sim.wind_round(seed, rnd)")
    imports = ('from __future__ import annotations\nimport contextlib, math\nfrom . import _sim as sim\n'
               'from ._sim import BLASTS, THROWN, W, _end_of_turn, _hurt, _land, _mines_tripped, _shove, fly, jump, walk   # noqa: F401\n\n')
    h = header("the Crater 1.5 parallel-play round engine (par_sim.py)", ["crater15/par_sim.py"], [
        "imports point at the vendored _sim; rules() is a no-op context manager (rules baked into _sim); wind_of uses sim.wind_round",
        "new_game and Game dropped (they need new_match); everything else (walk_b, jump_b, shove_b, shove_all, blast_many, blast_waves, trip_mines, run_moves, resolve_round, collide) verbatim"])
    return h + imports + body.rstrip() + "\n"


# ---------------------------------------------------------------- _parse.py
def make_parse():
    src = rd("crater15/parse.py")
    boxed = top_block(src, "def boxed_contents")
    check = top_block(src, "def _check")
    comp = top_block(src, "def to_compact")
    field = src[src.index("_FIELD = re.compile"):src.index("def parse_order")]
    order = top_block(src, "def parse_order")
    cut = 'CUT = ("length", "max_tokens", "max_output_tokens")\n\n\n'
    reply = ('def parse_reply(view, text, finish=None):\n    """Compact (ORDER) grammar only. -> {"action": validated dict | None, "invalid": reason | None, "note": str, "box": last box content | None}.\n'
             '    `view` = par.view(state, seat)."""\n    if finish in CUT: return {"action": None, "invalid": "reply cut off by the output cap", "note": "", "box": None}\n'
             '    if not isinstance(text, str): return {"action": None, "invalid": "no text", "note": "", "box": None}\n    boxes = boxed_contents(text)\n'
             '    if not boxes: return {"action": None, "invalid": "no \\\\boxed{} answer", "note": "", "box": None}\n    box = boxes[-1]\n'
             '    a, why, note = parse_order(view, box)\n    return {"action": a, "invalid": why, "note": note, "box": box}\n')
    imports = "from __future__ import annotations\nimport re\nfrom . import _par as P, _sim as sim\n\n"
    h = header("the Crater 1.5 answer parser (parse.py), compact grammar only", ["crater15/parse.py"], [
        "imports point at the vendored _par/_sim; the JSON / compact1 grammars (they need crater.protocol) are dropped; parse_reply has no `grammar` argument",
        "boxed_contents, _check, to_compact, parse_order verbatim"])
    return h + imports + cut + boxed + "\n\n" + check + "\n\n" + comp + "\n\n" + field + order + "\n\n" + reply


def main():
    for name, fn in (("_sim.py", make_sim), ("_par.py", make_par), ("_parse.py", make_parse)):
        t = fn()
        compile(t, name, "exec")
        open(os.path.join(OUT, name), "w").write(t)
        print("wrote", name, len(t.split("\n")), "lines", hashlib.sha256(t.encode()).hexdigest()[:12])


if __name__ == "__main__": main()
