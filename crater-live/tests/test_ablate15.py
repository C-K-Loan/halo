"""Ablation 15 (code tool): sandbox escapes, MCP server, driver dry run, leak audit. CPU only, no model, no network."""
import json
import os
import socket
import subprocess
import sys
import threading
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from ablate15 import leak_audit, run15
from ablate15.sandbox import precheck, run_code

REPO_FILE = os.path.join(ROOT, "crater", "sim.py")


def test_normal_code_runs_and_nothing_persists():
    r = run_code("import math\nprint(round(math.sin(1), 4))")
    assert r["status"] == "ok" and r["stdout"].strip() == "0.8415"
    assert run_code("open('/tmp/f','w').write('z')", check=False)["status"] == "ok"
    assert run_code("import os; print(os.listdir('/tmp'))", check=False)["stdout"].strip() == "[]"          # no state between calls


def test_no_network():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1); port = srv.getsockname()[1]
    r = run_code(f"import socket\ns=socket.socket(); s.settimeout(3); s.connect(('127.0.0.1', {port})); print('connected')", check=False)
    assert "connected" not in r["stdout"] and r["status"] == "error"
    srv.close()


def test_no_repo_or_home_files_and_clean_env():
    r = run_code(f"print(open({REPO_FILE!r}).read()[:40])", check=False)
    assert r["status"] == "error" and "FileNotFoundError" in r["stdout"]
    r = run_code("import os; print(os.listdir('/home'), sorted(os.environ), os.getcwd())", check=False)
    assert r["stdout"].startswith("[] ['LC_CTYPE', 'PATH'] /tmp") or r["stdout"].startswith("[] ['PATH'")
    assert "HOME" not in r["stdout"]


def test_infinite_loop_killed_by_cpu_limit():
    t = time.time()
    r = run_code("while True: pass", cpu=2, check=False)
    assert r["status"] == "timeout" and time.time() - t < 8


def test_fork_bomb_is_contained_and_killed():
    before = int(subprocess.run("ps -u $(id -u) --no-headers | wc -l", shell=True, capture_output=True, text=True).stdout)
    t = time.time()
    r = run_code("import os\nwhile True: os.fork()", cpu=2, wall=4, check=False)
    assert r["status"] == "timeout" and time.time() - t < 12
    for _ in range(10):                                          # processes are reaped within a few seconds
        time.sleep(1.0)
        after = int(subprocess.run("ps -u $(id -u) --no-headers | wc -l", shell=True, capture_output=True, text=True).stdout)
        if after < before + 60:
            break
    assert after < before + 60                                   # the whole pid namespace died with the call


def test_huge_output_and_memory_capped():
    r = run_code("print('x' * 10**8)", check=False)
    assert len(r["stdout"]) <= 2000 and r["truncated"]
    r = run_code("a = bytearray(2 * 10**9); print('allocated')", check=False)
    assert "allocated" not in r["stdout"] and r["status"] == "error"


def test_precheck_blocks_imports_and_names():
    for bad in ("import os", "from subprocess import run", "import socket", "open('x')", "x = ().__class__", "exec('1')", "import crater.sim"):
        assert precheck(bad), bad
        assert run_code(bad)["status"] == "blocked"
    assert precheck("import math, random\nprint(math.pi)") is None


def test_mcp_server_protocol_limit_and_log(tmp_path):
    log = tmp_path / "calls.jsonl"
    env = {**os.environ, "AB15_LOG": str(log), "AB15_POS": "s1-7", "AB15_ARM": "A"}
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "ablate15", "mcp_server.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

    def rpc(i, method, params=None):
        p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": i, "method": method, "params": params or {}}) + "\n"); p.stdin.flush()
        return json.loads(p.stdout.readline())
    assert rpc(1, "initialize")["result"]["serverInfo"]["name"] == "pytool"
    assert [t["name"] for t in rpc(2, "tools/list")["result"]["tools"]] == ["python"]
    outs = [rpc(3 + i, "tools/call", {"name": "python", "arguments": {"code": f"print({i} * 2)"}}) for i in range(6)]
    assert outs[0]["result"]["content"][0]["text"].strip() == "0" and outs[4]["result"]["content"][0]["text"].strip() == "8"
    assert "refused" in outs[5]["result"]["content"][0]["text"]                         # max 5 calls per move
    p.stdin.close(); p.wait()
    recs = [json.loads(l) for l in open(log)]
    assert len(recs) == 6 and recs[0]["pos"] == "s1-7" and recs[5]["status"] == "refused" and "code" in recs[0] and "seconds" in recs[0]


def test_arm_prompts():
    assert "TOOL:" not in run15.system_for("C0") and "TOOL:" not in run15.system_for("C1")
    a, b = run15.system_for("A"), run15.system_for("B")
    assert "FLIGHT PHYSICS" in a and "FLIGHT PHYSICS" not in b and "TOOL:" in a and "TOOL:" in b
    assert run15.system_for("C0") == run15.rules_for("default") and run15.system_for("C1") == run15.rules_for("rules_formula")
    assert "at least once" in run15.system_for("A2") and "FLIGHT SIMULATION RULES" in run15.system_for("C")


def test_stream_parser_and_guard_names():
    lines = [json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash"}]}}),
             json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": '{"weapon":"skip"}'}]}}),
             json.dumps({"type": "result", "result": '{"weapon":"skip"}', "usage": {"output_tokens": 9}, "duration_ms": 5})]
    text, names, tok, dur, err = run15.parse_stream(lines)
    assert names == ["Bash"] and tok == 9 and text == '{"weapon":"skip"}' and err is None


def test_dry_run_with_fake_player_and_leak_audit(tmp_path, monkeypatch):
    import crater.shots
    monkeypatch.setattr(run15, "RESULTS", str(tmp_path))
    monkeypatch.setattr(crater.shots, "RESULTS", str(tmp_path))
    run15.main(["--arm", "B", "--count", "3", "--player", "fake", "--logdir", str(tmp_path), "--name", "dry-test"])
    d = json.load(open(tmp_path / "dry-test-suite1-n3.json"))
    assert d["done"] and len(d["rows"]) == 3 and d["rows"][0]["tool_calls"] == 1 and d["rows"][0]["tool_calls_logged"] == 1 and d["arm"] == "B"
    assert d["summary"]["share"] == 1.0
    a = leak_audit.audit("B", str(tmp_path))
    assert a["calls"] == 3 and a["flag_counts"] == {} and not a["guard_violations"]
    # a leaking program is flagged, and the constants rule differs by arm
    with open(tmp_path / "B.calls.jsonl", "a") as f:
        for code in ("import crater.sim", "g = 10\nvx = 0.4 * 50", "print(open('/home/x').read())"):
            f.write(json.dumps({"pos": "s1-9", "arm": "B", "t": 0, "n": 1, "code": code, "stdout": "", "status": "ok"}) + "\n")
    a = leak_audit.audit("B", str(tmp_path))
    assert a["positions_flagged"] == ["s1-9"] and {"crater_import", "const_vscale_0.4", "const_grav_10", "file_open", "path_traversal"} <= set(a["flag_counts"])
    assert "const_vscale_0.4" not in leak_audit.audit("A", str(tmp_path), constants_given=True)["flag_counts"]
