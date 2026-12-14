#!/usr/bin/env python
"""Per-sample SFT loss from the tapped hidden state: equals a full-logit cross-entropy per sample (padded and packed
rows), a stable sample id, and a failing hook that never reaches the loss."""

import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from halo.callbacks.run_tables import RunTables
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.persample_loss import HiddenStateTap, per_sample_losses, sample_id, segment_ids
from halo.trainers.sft import DistributedSFTTrainer

HIDDEN, VOCAB = 8, 11


def _reference(hidden, labels, head, seg):
    logits = head(hidden[:, :-1]).float()
    token_loss = F.cross_entropy(
        logits.reshape(-1, VOCAB), labels[:, 1:].reshape(-1), ignore_index=LABEL_IGNORE_INDEX, reduction="none"
    )
    out = {}
    for s, loss, label in zip(
        seg[:, :-1].reshape(-1).tolist(), token_loss.tolist(), labels[:, 1:].reshape(-1).tolist(), strict=True
    ):
        if label != LABEL_IGNORE_INDEX:
            out[s] = out.get(s, 0.0) + loss
    return out


def test_padded_rows_match_the_full_logit_loss():
    torch.manual_seed(0)
    head, hidden = torch.nn.Linear(HIDDEN, VOCAB, bias=False), torch.randn(3, 9, HIDDEN)
    labels = torch.randint(0, VOCAB, (3, 9))
    labels[:, :4] = LABEL_IGNORE_INDEX  # the prompt
    labels[2, 6:] = LABEL_IGNORE_INDEX  # right padding
    rows = per_sample_losses(hidden, labels, None, head, chunk=5)
    seg = segment_ids(None, 3, 9, labels.device)
    reference = _reference(hidden, labels, head, seg)
    assert [r["loss_sum"] for r in rows] == pytest.approx([reference[i] for i in range(3)], rel=1e-5)
    assert [r["n_tokens"] for r in rows] == [5, 5, 2]
    assert rows[0]["loss_mean"] == pytest.approx(rows[0]["loss_sum"] / 5)


def test_a_packed_row_is_split_at_position_id_resets():
    torch.manual_seed(1)
    head, hidden = torch.nn.Linear(HIDDEN, VOCAB, bias=False), torch.randn(1, 10, HIDDEN)
    labels = torch.randint(0, VOCAB, (1, 10))
    labels[0, [0, 1, 5]] = LABEL_IGNORE_INDEX
    position_ids = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 0, 1, 2]])
    rows = per_sample_losses(hidden, labels, position_ids, head)
    reference = _reference(hidden, labels, head, segment_ids(position_ids, 1, 10, labels.device))
    assert [r["loss_sum"] for r in rows] == pytest.approx([reference[i] for i in sorted(reference)], rel=1e-5)
    assert len(rows) == 3


def test_sample_id_hashes_the_trained_tokens_only():
    ids = np.array([5, 9, 31000, 2], dtype=np.int64)
    assert sample_id(ids) == sample_id(ids.astype(np.int32)) and len(sample_id(ids)) == 16
    assert sample_id(ids) != sample_id(ids[:-1])


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(4, HIDDEN)
        self.lm_head = torch.nn.Linear(HIDDEN, VOCAB, bias=False)
        self.config = types.SimpleNamespace()
        self.base_model = self.model

    def get_output_embeddings(self):
        return self.lm_head


def test_the_tap_keeps_the_hidden_state_only_while_armed():
    model = _Tiny()
    tap = HiddenStateTap(model)
    x = torch.randn(2, 3, 4)
    model.model(x)
    assert tap.hidden is None
    tap.armed = True
    model.model(x)
    assert tap.hidden.shape == (2, 3, HIDDEN) and not tap.hidden.requires_grad
    tap.close()


def test_a_failing_per_sample_loss_does_not_reach_training(tmp_path, caplog, monkeypatch):
    tables = RunTables(str(tmp_path), "sft")
    tap = types.SimpleNamespace(
        armed=True, hidden=torch.randn(1, 4, HIDDEN), head=None, close=lambda: None
    )  # head=None fails
    me = types.SimpleNamespace(_run_tables=tables, _hidden_tap=tap)
    me._retire_on_repeated_failures = types.MethodType(DistributedSFTTrainer._retire_on_repeated_failures, me)
    DistributedSFTTrainer._buffer_persample_losses(me, torch.randint(0, VOCAB, (1, 4)), None)  # must not raise
    assert tables.failures.count == 1 and tap.armed is False and tap.hidden is None
    assert "per-sample loss failed" in caplog.text


def test_repeated_failures_switch_the_log_off(tmp_path):
    tables = RunTables(str(tmp_path), "sft")
    tables.failures.count = tables.failures.limit
    closed = []
    me = types.SimpleNamespace(_run_tables=tables, _hidden_tap=types.SimpleNamespace(close=lambda: closed.append(1)))
    DistributedSFTTrainer._retire_on_repeated_failures(me)
    assert me._run_tables is None and me._hidden_tap is None and closed == [1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
