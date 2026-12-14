"""Placebo reward: permute the rewards WITHIN each group of ``group_size`` samples of one prompt (reward_mode "shuffle").

The environment grades every episode alone (each episode is played in isolation, possibly in another worker), so a permutation cannot live in
``_grade_episode``. The trainer sees the whole batch: it calls :func:`shuffle_within_groups` on the batch rewards, in group order, right after the
environment rewards are collected. Real reward (validity bonus and safety term included) in, same multiset out, per group: the group mean, the spread
and every degenerate (all-equal) group are unchanged, only the link between a reply and its reward is cut. Deterministic in (seed, batch id, group).
Pure python, no torch: ``list`` in, ``list`` out."""
from __future__ import annotations

import random
from collections.abc import Sequence

SHUFFLE_KEY = "reward_shuffle"                 # stamped into trajectory.info by an environment run with reward_mode="shuffle"


def permutation(n: int, seed: int, batch_id: int, group_index: int) -> list[int]:
    idx = list(range(n))
    random.Random(f"reward-shuffle|{seed}|{batch_id}|{group_index}").shuffle(idx)
    return idx


def shuffle_within_groups(rewards: Sequence[float], group_size: int, seed: int, batch_id: int, valid: Sequence[bool] | None = None) -> list[float]:
    """Rewards in group order (consecutive blocks of ``group_size``). ``valid`` False entries (invalid episodes) keep their own reward and leave the permutation."""
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    if len(rewards) % group_size:
        raise ValueError(f"{len(rewards)} rewards do not split into groups of {group_size}")
    out = list(rewards)
    for g in range(len(rewards) // group_size):
        lo = g * group_size
        slots = [i for i in range(lo, lo + group_size) if valid is None or valid[i]]
        perm = permutation(len(slots), seed, batch_id, g)
        for dst, src in zip(slots, perm):
            out[dst] = rewards[slots[src]]
    return out


def shuffle_report(before: Sequence[float], after: Sequence[float], group_size: int, valid: Sequence[bool] | None = None) -> dict[str, float]:
    """How much the permutation actually moved: share of (valid) samples whose reward changed, share of groups whose valid rewards are all equal (nothing can change there)."""
    ok = [True] * len(before) if valid is None else list(valid)
    n_ok = sum(ok); groups = len(before) // group_size if group_size else 0
    changed = sum(1 for b, a, v in zip(before, after, ok) if v and a != b)
    flat = 0
    for g in range(groups):
        vals = {before[i] for i in range(g * group_size, (g + 1) * group_size) if ok[i]}
        flat += len(vals) <= 1
    return {"changed_frac": changed / n_ok if n_ok else 0.0, "equal_group_frac": flat / groups if groups else 0.0, "samples": float(n_ok), "groups": float(groups)}


def maybe_shuffle(rewards: Sequence[float], infos: Sequence[dict | None], invalid: Sequence[bool], group_size: int, batch_id: int, train: bool):
    """The trainer hook. Marker absent (the real arm) or not training: returns (rewards, None) with the SAME list object, shuffle_within_groups is never called.
    Marker present: (permuted rewards, shuffle_report)."""
    marker = next((i[SHUFFLE_KEY] for i in infos if i is not None and SHUFFLE_KEY in i), None)
    if marker is None or not train:
        return rewards, None
    ok = [not x for x in invalid]
    out = shuffle_within_groups(rewards, group_size, int(marker["seed"]), batch_id, ok)
    return out, shuffle_report(rewards, out, group_size, ok)
