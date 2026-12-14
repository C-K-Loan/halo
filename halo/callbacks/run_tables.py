"""Run tables for offline analysis: one row per update (``updates.jsonl``: grad norm before and after clipping, learning
rate, a parameter-update probe, the logged metrics) and one row per training sample and update (``persample/upd-N.jsonl``),
joined on ``run_id``, ``update`` and ``sample_id``. Numbers and ids only, no text. Every write is atomic (temp file, then
rename) and a failure is logged and swallowed: a table never stops a run."""

import contextlib
import gzip
import json
import logging
import math
import os
from collections.abc import Iterator, Sequence

import torch
from transformers import TrainerCallback

from halo.env import persample_log_enabled, persample_run_id
from halo.runtime.ranks import get_global_rank

try:
    import zstandard
except ImportError:
    zstandard = None

logger = logging.getLogger(__name__)

PERSAMPLE_DIR = "persample"
UPDATES_FILE = "updates.jsonl"
# Elements of the parameter subset the update-size probe copies each step (a 3B model's full copy would be ~6 GB).
PROBE_ELEMENTS = 32_000_000
_WARN_LIMIT = 5


class TableFailures:
    """Counts swallowed write failures, logging the first few."""

    limit = _WARN_LIMIT

    def __init__(self) -> None:
        self.count = 0

    @contextlib.contextmanager
    def guard(self, what: str) -> Iterator[None]:
        try:
            yield
        except Exception as error:
            self.count += 1
            if self.count <= _WARN_LIMIT:
                logger.warning(f"{what} failed and is skipped, training continues: {type(error).__name__}: {error}")


def _atomic_write(path: str, data: bytes) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as handle:
        handle.write(data)
    os.replace(tmp, path)


def _dump_rows(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n" for row in rows).encode()


class RunTables:
    """Writer for one stage's tables under ``output_dir``. Rank 0 writes ``persample/upd-N.jsonl``, any other rank
    ``persample/upd-N.rankR.jsonl``; ``merge_persample`` joins them."""

    def __init__(self, output_dir: str, stage: str, run_id: str | None = None, rank: int = 0) -> None:
        self.output_dir, self.stage, self.rank = output_dir, stage, rank
        self.run_id = run_id or persample_run_id()
        self.failures = TableFailures()
        self._updates: dict[int, dict] = {}
        self._loaded = False
        self.pending: list[dict] = []
        self._notes: dict[int, dict] = {}

    def write_persample(self, update: int, rows: Sequence[dict]) -> bool:
        """One shard per update, replaced whole on a redo (resume), so no row is ever written twice."""
        with self.failures.guard(f"per-sample log of update {update}"):
            stamped = [
                {"run_id": self.run_id, "stage": self.stage, "update": update}
                | {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
                for row in rows
            ]
            suffix = "" if self.rank == 0 else f".rank{self.rank}"
            directory = os.path.join(self.output_dir, PERSAMPLE_DIR)
            os.makedirs(directory, exist_ok=True)
            _atomic_write(os.path.join(directory, f"upd-{update:06d}{suffix}.jsonl"), _dump_rows(stamped))
            return True
        return False

    def flush_pending(self, update: int) -> bool:
        """Writes the rows a trainer buffered over an update's micro-batches, then empties the buffer."""
        rows, self.pending = self.pending, []
        return bool(rows) and self.write_persample(update, rows)

    def note_update(self, update: int, fields: dict) -> None:
        """Extra columns for the update row a later ``write_update_row`` at or after ``update`` writes (the trainer builds
        its batch before the optimizer step the row is logged at)."""
        self._notes.setdefault(update, {}).update(fields)

    def write_update_row(self, update: int, row: dict) -> bool:
        """The whole (small) per-update table is rewritten atomically, keyed by update, so a resume overwrites."""
        with self.failures.guard(f"update row {update}"):
            path = os.path.join(self.output_dir, UPDATES_FILE)
            if not self._loaded:
                self._loaded = True
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as handle:
                        self._updates = {r["update"]: r for r in map(json.loads, handle) if "update" in r}
            due = sorted(k for k in self._notes if k <= update)
            extra = {key: value for k in due for key, value in self._notes.pop(k).items()}
            self._updates[update] = {"run_id": self.run_id, "stage": self.stage, "update": update, **row, **extra}
            os.makedirs(self.output_dir, exist_ok=True)
            _atomic_write(path, _dump_rows([self._updates[k] for k in sorted(self._updates)]))
            return True
        return False


def merge_persample(output_dir: str, compress: bool = True) -> str | None:
    """The shards in update order as one ``persample.jsonl`` (``.zst`` when ``zstandard`` imports, else ``.gz``).
    Returns the path, or ``None`` with no shards."""
    directory = os.path.join(output_dir, PERSAMPLE_DIR)
    if not os.path.isdir(directory):
        return None
    shards = sorted(name for name in os.listdir(directory) if name.startswith("upd-") and name.endswith(".jsonl"))
    if not shards:
        return None
    parts = []
    for name in shards:
        with open(os.path.join(directory, name), "rb") as handle:
            parts.append(handle.read())
    data = b"".join(parts)
    if not compress:
        name = "persample.jsonl"
    elif zstandard is not None:
        name, data = "persample.jsonl.zst", zstandard.ZstdCompressor(level=19).compress(data)
    else:
        name, data = "persample.jsonl.gz", gzip.compress(data, 9, mtime=0)
    path = os.path.join(output_dir, name)
    _atomic_write(path, data)
    return path


def finite_or_none(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _local_tensor(param: torch.Tensor) -> torch.Tensor:
    return param.to_local() if hasattr(param, "to_local") else param


class RunTablesCallback(TrainerCallback):
    """Per-update row from the trainer's log (set ``logging_steps: 1`` for every update): grad norm before clipping as
    logged and after (``min(norm, max_grad_norm)``), learning rate, every numeric logged metric, and an update-size probe:
    the L2 norm of the step's change over a fixed parameter subset (~``PROBE_ELEMENTS`` elements, this rank's shard)."""

    def __init__(self, tables: RunTables, probe_elements: int = PROBE_ELEMENTS) -> None:
        self.tables, self.probe_elements = tables, probe_elements
        self._probe: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._probe_names: list[str] | None = None
        self._chosen: list[tuple[str, torch.Tensor]] = []
        self._delta_sq = self._param_sq = None

    def _pick_probe(self, model) -> list[tuple[str, torch.Tensor]]:
        """Evenly spaced trainable tensors up to the budget: stable across steps, spread over depth."""
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable:
            return []
        stride = max(1, len(trainable) // 64)
        picked, total = [], 0
        for name, param in trainable[::stride]:
            size = _local_tensor(param).numel()
            if total + size > self.probe_elements and picked:
                continue
            picked.append((name, param))
            total += size
        return picked

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        with self.tables.failures.guard("update-size probe snapshot"):
            if self._probe_names is None:
                self._probe_names = []
                self._chosen = self._pick_probe(model)
                self._probe_names = [n for n, _ in self._chosen]
            self._probe = [(p, _local_tensor(p).detach().clone()) for _, p in self._chosen]

    def on_optimizer_step(self, args, state, control, **kwargs):
        with self.tables.failures.guard("update-size probe"):
            delta = param = torch.zeros((), dtype=torch.float64)
            for tensor, before in self._probe:
                after = _local_tensor(tensor).detach()
                delta = delta + (after.double() - before.double()).pow(2).sum().cpu()
                param = param + after.double().pow(2).sum().cpu()
            self._delta_sq, self._param_sq = float(delta), float(param)
            self._probe = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or ("loss" not in logs and "grad_norm" not in logs):
            return
        with self.tables.failures.guard("update row"):
            pre = finite_or_none(logs.get("grad_norm"))
            cap = getattr(args, "max_grad_norm", None)
            post = pre if pre is None or not cap or cap <= 0 else min(pre, float(cap))
            update_norm = None if self._delta_sq is None else math.sqrt(self._delta_sq)
            param_norm = None if self._param_sq is None else math.sqrt(self._param_sq)
            row = {
                "grad_norm_pre_clip": pre,
                "grad_norm_post_clip": post,
                "lr": finite_or_none(logs.get("learning_rate")),
                "update_norm_probe": update_norm,
                "param_norm_probe": param_norm,
                "update_rel_probe": None if not param_norm or update_norm is None else update_norm / param_norm,
                "probe_tensors": 0 if self._probe_names is None else len(self._probe_names),
                "metrics": {k: v for k, v in ((k, finite_or_none(v)) for k, v in logs.items()) if v is not None},
            }
            self.tables.write_update_row(int(state.global_step), row)

    def on_step_end(self, args, state, control, **kwargs):
        self.tables.flush_pending(int(state.global_step))

    def on_train_end(self, args, state, control, **kwargs):
        with self.tables.failures.guard("per-sample merge"):
            merge_persample(self.tables.output_dir)


def build_run_tables(output_dir: str, stage: str, enabled: bool | None = None) -> RunTables | None:
    """``None`` unless the flag (``HALO_PERSAMPLE_LOG``, or an explicit ``enabled``) is on."""
    if not (persample_log_enabled() if enabled is None else enabled):
        return None
    return RunTables(output_dir, stage, rank=get_global_rank())
