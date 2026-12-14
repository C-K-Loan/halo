"""Shuffled-label SFT control (card 15): every row's label differs from its true one, prompts unchanged, label multiset preserved, permutation has no fixed points."""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
def test_shuffled_labels():
    a = [json.loads(l) for l in open(f"{R}/aimsft-action-n6000.jsonl")]; b = [json.loads(l) for l in open(f"{R}/aimsft-action-n6000-shuf.jsonl")]
    perm = json.load(open(f"{R}/aimsft-action-n6000-shuf.perm.json"))["permutation"]
    assert len(a) == len(b) == len(perm) and sorted(perm) == list(range(len(a)))
    assert all(p != i for i, p in enumerate(perm))
    for x, y in zip(a, b):
        assert x["messages"][:2] == y["messages"][:2]                       # same system + observation
        assert x["messages"][2]["content"] != y["messages"][2]["content"]   # label differs for EVERY row
    assert sorted(x["messages"][2]["content"] for x in a) == sorted(y["messages"][2]["content"] for y in b)
