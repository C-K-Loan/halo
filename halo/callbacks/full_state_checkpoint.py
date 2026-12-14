"""``full_state_at_steps``: a full resumable checkpoint (optimizer, scheduler, RNG, trainer state, dataloader position)
at the listed updates, while every other save stays whatever ``save_only_model`` says (weights-only under ``true``).

The step's own ``checkpoint-N`` is written full (the weights files are the same ones a weights-only save writes, so it
is also the upload and the parent), by lifting ``save_only_model`` for exactly that save: ``on_step_end`` runs before the
base's ``_maybe_log_save_evaluate`` saves, ``on_save`` runs right after it."""

import fnmatch
import hashlib
import json
import logging
import os
import re

from transformers import TrainerCallback

logger = logging.getLogger(__name__)

# ``full_state_every`` (rolling full state). The step's own ``checkpoint-N`` is the full state; HF's save
# stages it in ``tmp-checkpoint-N`` and renames, so ``checkpoint-N`` never appears half written. On top of that a
# manifest is the COMMIT: it is written last (tmp file, fsync, atomic rename), so a directory without it is never a
# resumable full state. The previous rolling state loses only its optimizer/RNG files (its weights stay as an ordinary
# weights-only checkpoint, which is what evals and the parent link read) and only after the new one is verified.
MANIFEST = "full_state_manifest.json"
DELETING = MANIFEST + ".deleting"
FAILED = "full_state.FAILED"
# the files a weights-only save does not write (halo/checkpoint/format.py: OPTIMIZER_STATE_FILES, OPTIMIZER_META_FILE,
# OPTIMIZER_SHARD_GLOB, RESUME_SIDECAR_PREFIXES)
HEAVY_PATTERNS = ("optimizer.pt", "optimizer.bin", "optimizer_meta.pt", "optimizer_shard_*.pt", "rng_state*")
OPTIMIZER_PATTERNS = ("optimizer.pt", "optimizer.bin", "optimizer_shard_*.pt")
WEIGHT_PATTERNS = ("*.safetensors", "pytorch_model*.bin", "adapter_model*")
FULL_HASH_LIMIT = 256 * 2**20  # files up to this size are hashed whole, bigger ones by size + first and last 4 MiB
SAMPLE = 4 * 2**20
_STEP = re.compile(r"^checkpoint-(\d+)$")


def parse_full_state_every(value) -> int | None:
    """``None`` = off, else an int >= 1 (no bool)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"full_state_every must be None or an integer >= 1, got {value!r}")
    return value


def _matches(name: str, patterns) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _fsync_path(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _digest(path: str, size: int) -> tuple[str, str]:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if size <= FULL_HASH_LIMIT:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            return h.hexdigest(), "full"
        h.update(f.read(SAMPLE))
        f.seek(size - SAMPLE)
        h.update(f.read(SAMPLE))
        return h.hexdigest(), "sampled"


def _payload_files(ckpt_dir: str) -> list[str]:
    skip = {MANIFEST, MANIFEST + ".tmp", DELETING, FAILED}
    return sorted(n for n in os.listdir(ckpt_dir) if n not in skip and os.path.isfile(os.path.join(ckpt_dir, n)))


def _trainer_step(ckpt_dir: str):
    try:
        with open(os.path.join(ckpt_dir, "trainer_state.json")) as f:
            return json.load(f).get("global_step")
    except (OSError, ValueError):
        return None


def verify_full_state(ckpt_dir: str, deep: bool = False, manifest: str = MANIFEST) -> tuple[bool, str]:
    """(ok, reason): a manifest exists, every file in it is present with the recorded size (``deep``: and hash), the
    directory still holds weights, an optimizer file and ``trainer_state.json``, and that file's global_step is the step
    the manifest was written for."""
    try:
        with open(os.path.join(ckpt_dir, manifest)) as f:
            man = json.load(f)
    except (OSError, ValueError) as e:
        return False, f"no readable manifest ({type(e).__name__})"
    files = man.get("files") or {}
    for name, rec in files.items():
        path = os.path.join(ckpt_dir, name)
        if not os.path.isfile(path):
            return False, f"missing {name}"
        size = os.path.getsize(path)
        if size != rec["size"]:
            return False, f"size of {name}: {size} != {rec['size']}"
        if deep and _digest(path, size)[0] != rec["sha256"]:
            return False, f"hash of {name}"
    names = list(files)
    if not any(_matches(n, WEIGHT_PATTERNS) for n in names):
        return False, "no weights file in the manifest"
    if not any(_matches(n, OPTIMIZER_PATTERNS) for n in names):
        return False, "no optimizer file in the manifest"
    if "trainer_state.json" not in files:
        return False, "no trainer_state.json in the manifest"
    if _trainer_step(ckpt_dir) != man.get("step"):
        return False, f"trainer_state global_step {_trainer_step(ckpt_dir)} != manifest step {man.get('step')}"
    return True, "ok"


def commit_full_state(ckpt_dir: str, step: int, kind: str) -> tuple[bool, str]:
    """Hash and fsync the files, check the full state is complete, then publish the manifest by an atomic rename. A
    directory that fails is marked ``full_state.FAILED`` and gets no manifest."""
    tmp = os.path.join(ckpt_dir, MANIFEST + ".tmp")
    try:
        files = {}
        for name in _payload_files(ckpt_dir):
            path = os.path.join(ckpt_dir, name)
            _fsync_path(path)
            size = os.path.getsize(path)
            sha, how = _digest(path, size)
            files[name] = {"size": size, "sha256": sha, "hashed": how}
        with open(tmp, "w") as f:
            json.dump({"step": step, "kind": kind, "files": files}, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        ok, why = verify_full_state(ckpt_dir, manifest=MANIFEST + ".tmp")  # checked BEFORE it becomes the commit marker
        if not ok:
            raise RuntimeError(why)
        os.replace(tmp, os.path.join(ckpt_dir, MANIFEST))
        _fsync_path(ckpt_dir)
        return True, "ok"
    except Exception as e:  # noqa: BLE001 (a failed verification must never kill training; it is logged and marked)
        if os.path.exists(tmp):
            os.unlink(tmp)
        try:
            with open(os.path.join(ckpt_dir, FAILED), "w") as f:
                f.write(f"{type(e).__name__}: {e}\n")
        except OSError:
            pass
        return False, f"{type(e).__name__}: {e}"


def list_full_states(output_dir: str, deep: bool = False) -> list[tuple[int, str, str]]:
    """Verified full states under ``output_dir`` as (step, path, kind), oldest first."""
    found = []
    if not os.path.isdir(output_dir):
        return found
    for name in os.listdir(output_dir):
        m = _STEP.match(name)
        path = os.path.join(output_dir, name)
        if not m or not os.path.isdir(path) or not os.path.exists(os.path.join(path, MANIFEST)):
            continue
        if verify_full_state(path, deep=deep)[0]:
            with open(os.path.join(path, MANIFEST)) as f:
                found.append((int(m.group(1)), path, json.load(f).get("kind", "rolling")))
    return sorted(found)


def latest_verified_full_state(output_dir: str, deep: bool = False) -> str | None:
    """The newest ``checkpoint-N`` whose full state verifies (the one a resume should load), else ``None``."""
    states = list_full_states(output_dir, deep=deep)
    return states[-1][1] if states else None


def demote_full_state(ckpt_dir: str) -> None:
    """Remove the optimizer/RNG files of a full state, leaving a weights-only checkpoint. The manifest goes FIRST (an
    atomic rename), so a crash part way leaves a directory that is no longer a full state, never a half one."""
    man = os.path.join(ckpt_dir, MANIFEST)
    if os.path.exists(man):
        os.replace(man, os.path.join(ckpt_dir, DELETING))
    for name in os.listdir(ckpt_dir):
        if _matches(name, HEAVY_PATTERNS):
            os.unlink(os.path.join(ckpt_dir, name))
    leftover = os.path.join(ckpt_dir, DELETING)
    if os.path.exists(leftover):
        os.unlink(leftover)


def finish_interrupted_demotions(output_dir: str) -> None:
    if not os.path.isdir(output_dir):
        return
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if _STEP.match(name) and os.path.exists(os.path.join(path, DELETING)):
            demote_full_state(path)


def prune_rolling(output_dir: str, newest_step: int) -> list[str]:
    """Demote every verified ROLLING full state older than ``newest_step``, and the heavy files of failed ones. Runs only
    when ``checkpoint-<newest_step>`` verifies again right now, so the only verified full state is never touched; a
    kept state (``kind: keep``) never is."""
    newest = os.path.join(output_dir, f"checkpoint-{newest_step}")
    if not verify_full_state(newest)[0]:
        return []
    done = []
    for step, path, kind in list_full_states(output_dir):
        if kind == "rolling" and step < newest_step:
            demote_full_state(path)
            done.append(path)
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        m = _STEP.match(name)
        if m and int(m.group(1)) != newest_step and os.path.exists(os.path.join(path, FAILED)):
            demote_full_state(path)
            os.unlink(os.path.join(path, FAILED))
            done.append(path)
    return done


def parse_full_state_steps(value) -> tuple[int, ...]:
    """The validated step list: ints >= 1 (no bool), no duplicates; ``None`` or empty = off."""
    if value is None:
        return ()
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(f"full_state_at_steps must be a list of integers >= 1, got {value!r}")
    steps = tuple(value)
    for step in steps:
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError(f"full_state_at_steps must be a list of integers >= 1, got {step!r}")
    if len(set(steps)) != len(steps):
        raise ValueError(f"full_state_at_steps lists a step twice: {list(steps)}")
    return steps


class FullStateCheckpointCallback(TrainerCallback):
    """``steps`` = ``full_state_at_steps`` (kept for good), ``every`` = ``full_state_every`` (rolling, None = off)."""

    def __init__(self, steps, every=None):
        self.steps = frozenset(parse_full_state_steps(steps))
        self.every = parse_full_state_every(every)
        self._lifted = False
        self.failures = []

    def _full_at(self, step: int) -> bool:
        return step in self.steps or (self.every is not None and step % self.every == 0)

    def on_train_begin(self, args, state, control, **kwargs):
        if self.every is not None:
            finish_interrupted_demotions(args.output_dir)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self._full_at(state.global_step) and not self._lifted:
            self._lifted = bool(args.save_only_model)
            args.save_only_model = False
            control.should_save = True  # also when the step is not a save_steps multiple
        return control

    def on_save(self, args, state, control, **kwargs):
        if self._lifted:
            args.save_only_model = True
            self._lifted = False
        if self.every is not None and self._full_at(state.global_step) and getattr(state, "is_world_process_zero", True):
            self._commit_and_prune(args, state)
        return control

    def _commit_and_prune(self, args, state) -> None:
        step = state.global_step
        ckpt = os.path.join(args.output_dir, f"checkpoint-{step}")
        ok, why = commit_full_state(ckpt, step, "keep" if step in self.steps else "rolling")
        if not ok:  # the older full states stay untouched
            self.failures.append((step, why))
            logger.error("full state at update %d NOT verified (%s): the previous full state is kept", step, why)
            return
        if os.environ.get("CRATER_SMOKE_EXIT_AFTER_COMMIT") == str(step):  # smoke S5k only: die between the write and the delete
            os._exit(137)
        for path in prune_rolling(args.output_dir, step):
            logger.info("full state %s demoted to weights-only (superseded by update %d)", path, step)
