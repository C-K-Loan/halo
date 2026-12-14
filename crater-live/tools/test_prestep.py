"""CPU test of tools/prestep.py (no snapshot: that tool has its own test). Run: python3 tools/test_prestep.py"""
import os, sys, tempfile, json
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prestep as P


def test_writes_provenance_and_refuses_missing():
    with tempfile.TemporaryDirectory() as d:
        cfg, data = os.path.join(d, "c.yaml"), os.path.join(d, "t.jsonl")
        open(cfg, "w").write("seed: 1\n"); open(data, "w").write("{}\n")
        assert P.main(["--stage", "X", "--run-dir", d + "/run", "--config", cfg, "--files", data, "--no-snapshot"]) == 0
        pv = d + "/run/provenance"
        assert open(pv + "/datasets.sha256").read().split()[0] == P.sha256_file(data)
        assert open(pv + "/config.yaml").read() == "seed: 1\n" and os.path.exists(pv + "/PRESTEP_OK")
        assert json.load(open(pv + "/env.json"))["stage"] == "X"
        assert P.main(["--stage", "X", "--run-dir", d + "/r2", "--config", cfg, "--files", d + "/nope", "--no-snapshot"]) == 2
        assert not os.path.exists(d + "/r2/provenance/PRESTEP_OK")


if __name__ == "__main__":
    test_writes_provenance_and_refuses_missing(); print("1 passed")
