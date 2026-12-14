"""CPU test of crater15/export_n1.py on a tiny synthetic set. Run: python3 crater15/tests/test_export_n1.py"""
import sys, os, json, tempfile
sys.dont_write_bytecode = True
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "results", "crater15_dataset_filter"))
from crater15 import export_n1 as X
import compute as C


def mk(game, kind, rnd, seat, ply=None):
    m = {"game": game, "kind_id": kind, "map_seed": 1, "round": rnd, "seat": seat}
    if ply: m["ply"] = ply
    return {"messages": [{"role": "user", "content": "p"}, {"role": "assistant", "content": "r"}], "meta": m}


def test_n1_export_rows_ids_sha():
    with tempfile.TemporaryDirectory() as d:
        rows = [mk("T1-g01", "T1", 1, "A"), mk("T1-g01", "T1", 2, "A"), mk("T2-g01", "T2", 1, "B")]
        src, dst = os.path.join(d, "sft.jsonl"), os.path.join(d, "sft_n1.jsonl")
        open(src, "w").write("".join(json.dumps(r) + "\n" for r in rows))
        mv = lambda sd, dl: {"sd": sd, "dl": dl, "out": 0, "far": 0}
        cache = {"games": [{"mode": "sim", "id": "T1-g01", "moves": [mv(5, 0), mv(0, 9)]}, {"mode": "sim", "id": "T2-g01", "moves": [mv(3, 3)]}]}
        man = X.export("sim", src, dst, cache, C.row_ok)
        out = [json.loads(l) for l in open(dst)]
        assert man["rows"] == 2 and man["dropped"] == 1 and man["dropped_per_type"] == {"T1": 1}      # sd 5 > dl 0 dropped; equal kept
        assert [r["meta"]["row_id"] for r in out] == ["sim:T1-g01:r2:A", "sim:T2-g01:r1:B"]
        assert man["output_sha256"] == X.sha256_file(dst) and man["source_sha256"] == X.sha256_file(src)
        assert os.path.exists(dst.replace(".jsonl", ".manifest.json")) and man["sft_steps_3_passes_batch32"] == 3
        cache["games"][0]["moves"].pop()
        try: X.export("sim", src, dst, cache, C.row_ok)
        except ValueError: pass
        else: raise AssertionError("stale cache accepted")


def test_alt_order_by_ply():
    with tempfile.TemporaryDirectory() as d:
        rows = [mk("T1-g02", "T1", 2, "A", ply=3), mk("T1-g02", "T1", 1, "A", ply=1)]       # file order reversed
        src, dst = os.path.join(d, "sft.jsonl"), os.path.join(d, "o.jsonl")
        open(src, "w").write("".join(json.dumps(r) + "\n" for r in rows))
        cache = {"games": [{"mode": "alt", "id": "T1-g02", "moves": [{"sd": 9, "dl": 0, "out": 0, "far": 0}, {"sd": 0, "dl": 1, "out": 0, "far": 0}]}]}
        X.export("alt", src, dst, cache, C.row_ok)
        assert [json.loads(l)["meta"]["ply"] for l in open(dst)] == [3]                    # ply 1 = first cached move (dropped)


if __name__ == "__main__":
    test_n1_export_rows_ids_sha(); test_alt_order_by_ply(); print("2 passed")
