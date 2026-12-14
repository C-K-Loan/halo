"""Per-sample SFT loss beside a fused-CE (Liger ``skip_logits``) forward that returns no logits: a forward hook keeps the
backbone's last hidden state, and a no-grad chunked cross-entropy over the loss positions only gives each sample's summed
loss and token count. A sample is a document of a packed row (a position-id reset) or a padded row."""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model

# Loss positions scored per head matmul: bounds the transient logits at chunk x vocabulary floats.
CHUNK_POSITIONS = 2048
SAMPLE_ID_HEX = 16


def sample_id(label_ids: np.ndarray) -> str:
    """First 16 hex of the sha1 of the sample's trained token ids (every label that is not ignored, in order) as
    little-endian int32: a dataset builder derives the same id from its tokenized reply."""
    return hashlib.sha1(np.ascontiguousarray(label_ids, dtype="<i4").tobytes()).hexdigest()[:SAMPLE_ID_HEX]


def segment_ids(position_ids: torch.Tensor | None, batch: int, length: int, device) -> torch.Tensor:
    """``[batch, length]`` sample index: a new sample at every position id 0 (and every row start)."""
    if position_ids is None:
        return torch.arange(batch, device=device).unsqueeze(1).expand(batch, length)
    starts = (position_ids == 0).clone()
    starts[:, 0] = True
    return starts.reshape(-1).cumsum(0).reshape(batch, length) - 1


@torch.no_grad()
def per_sample_losses(
    hidden: torch.Tensor,
    labels: torch.Tensor,
    position_ids: torch.Tensor | None,
    head: torch.nn.Module,
    chunk: int = CHUNK_POSITIONS,
) -> list[dict]:
    """One dict per sample that has a loss token: ``sample_id``, ``loss_sum``, ``n_tokens``, ``loss_mean``."""
    batch, length = labels.shape
    targets = labels[:, 1:]
    mask = targets != LABEL_IGNORE_INDEX
    seg = segment_ids(position_ids, batch, length, labels.device)[:, :-1][mask]
    flat_targets = targets[mask]
    states = hidden[:, :-1][mask]
    losses = torch.cat(
        [
            F.cross_entropy(head(states[i : i + chunk]).float(), flat_targets[i : i + chunk], reduction="none")
            for i in range(0, states.size(0), chunk)
        ]
        or [states.new_zeros(0).float()]
    )
    size = int(seg.max().item()) + 1 if seg.numel() else 0
    loss_sum = torch.zeros(size, device=losses.device, dtype=torch.float32).index_add_(0, seg, losses)
    counts = torch.bincount(seg, minlength=size)
    seg_cpu, ids_cpu, sums, tokens = seg.cpu().numpy(), flat_targets.cpu().numpy(), loss_sum.cpu(), counts.cpu()
    rows = []
    for index in np.flatnonzero(tokens.numpy()):
        n_tokens = int(tokens[index])
        total = float(sums[index])
        rows.append(
            {
                "sample_id": sample_id(ids_cpu[seg_cpu == index]),
                "loss_sum": total,
                "n_tokens": n_tokens,
                "loss_mean": total / n_tokens,
            }
        )
    return rows


class HiddenStateTap:
    """Forward hook on the backbone that keeps the last hidden state while armed, and nothing otherwise."""

    def __init__(self, model: torch.nn.Module) -> None:
        backbone = hidden_state_backbone(model)
        if backbone is None:
            raise ValueError("no backbone to tap for the per-sample loss")
        self.head = base_transformers_model(model).get_output_embeddings()
        if self.head is None:
            raise ValueError("the model has no output embedding for the per-sample loss")
        self.armed = False
        self.hidden: torch.Tensor | None = None
        self._handle = backbone.register_forward_hook(self._keep)

    def _keep(self, module, args, output) -> None:
        if self.armed:
            hidden = output if isinstance(output, torch.Tensor) else getattr(output, "last_hidden_state", output[0])
            self.hidden = hidden.detach()

    def close(self) -> None:
        self._handle.remove()
        self.hidden = None
