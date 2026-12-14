"""Stage timing for one episode, no Halo or torch needed (unit-testable on evalhost).

    acc = Acc(); token = use(acc)          # inside an env call
    ... wrapped functions add into acc.stage / acc.calls ...
    release(token)

`wrap_module(module, names)` rebinds module-level functions with timers that add to the current episode's Acc, so we
get parse / oracle / sim / observe splits without editing the code under test.
"""
import contextvars, time
from collections import defaultdict

_cur = contextvars.ContextVar("crater_perf_acc", default=None)


class Acc:
    def __init__(self):
        self.stage = defaultdict(float)
        self.calls = defaultdict(int)


def use(acc):
    return _cur.set(acc)


def release(token):
    _cur.reset(token)


def timed(name, fn):
    def wrapper(*a, **k):
        acc = _cur.get()
        if acc is None:
            return fn(*a, **k)
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            acc.stage[name] += time.perf_counter() - t
            acc.calls[name] += 1
    wrapper.__wrapped_for_perf__ = True
    return wrapper


def wrap_module(module, names):
    """Idempotent."""
    for n in names:
        f = getattr(module, n)
        if not getattr(f, "__wrapped_for_perf__", False):
            setattr(module, n, timed(n, f))
