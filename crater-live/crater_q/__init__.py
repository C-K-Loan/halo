"""crater_q: Crater question-stage generator + grader (cut-down first version: shot landing, damage, move outcome, hit a column).
Self-contained: vendored engine (_sim, _par, _parse), no sys.path edits, no reads outside this package. Import-time engine check: see guard.py.
Interface for other code:  from crater_q.grader import grade ;  from crater_q.data import load_rows"""
from .guard import assert_engine_ok, EngineMismatch

assert_engine_ok()
__version__ = "1"
