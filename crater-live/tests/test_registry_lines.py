"""Registry lines of halo-image/registry.py (CPU, no Halo import: the file is parsed, not executed; the import targets are checked to exist).
Run: python3 tests/test_registry_lines.py"""
import ast, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REG = os.path.join(ROOT, "halo-image", "registry.py")


def lines():
    """-> {env name: (module, class)} for every `try: from M import C; register_environment("name", lambda c: C(**c))` block."""
    out = {}
    for node in ast.parse(open(REG).read()).body:
        if not isinstance(node, ast.Try): continue
        imp = [n for n in node.body if isinstance(n, ast.ImportFrom)]
        reg = [n.value for n in node.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
               and getattr(n.value.func, "id", "") == "register_environment"]
        for i, r in zip(imp, reg):
            out[r.args[0].value] = (i.module, i.names[0].name)
    return out


def test_crater_spiral_and_crater_q_registered():
    L = lines()
    assert L["crater_spiral"] == ("crater.spiral_env", "SpiralCraterEnvironment"), L
    assert L["crater_q"] == ("crater_q.halo_env", "CraterQEnvironment"), L
    for k in ("crater", "crater_math", "crater_timed"): assert k in L, k
    assert L["crater_p1_selfplay"] == ("crater_p1.halo_env", "CraterP1SelfPlayEnvironment"), L      #
    assert len(L) == len(set(L)), "duplicate registration name"


def test_import_targets_exist():
    for name, (mod, cls) in lines().items():
        if mod.startswith("perf."): continue                               # perf is not part of this tree
        path = os.path.join(ROOT, *mod.split(".")) + ".py"
        assert os.path.exists(path), (name, path)
        assert f"class {cls}" in open(path).read(), (name, cls)


if __name__ == "__main__":
    test_crater_spiral_and_crater_q_registered(); test_import_targets_exist(); print("2 passed")
