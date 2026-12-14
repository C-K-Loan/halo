"""Row IO. A row is a dict with at least: id, family, prompt, answer, scene, tol, map_seed (plus band, kind, round, source, scene_id, mode, map_type, params, axes)."""
from __future__ import annotations

import json
from collections import Counter

REQUIRED = ("id", "family", "prompt", "answer", "scene", "tol", "map_seed")


def _fix(r: dict) -> dict:
    for k in ("scene", "tol", "params"):
        if isinstance(r.get(k), str): r[k] = json.loads(r[k])
    missing = [k for k in REQUIRED if k not in r]
    if missing: raise ValueError(f"row {r.get('id')} lacks {missing}")
    return r


def iter_rows(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line: yield _fix(json.loads(line))


def load_rows(path) -> list:
    """Read a jsonl file written by build_dataset.py. `scene` and `tol` come back as dicts (a JSON string in the file is parsed too)."""
    return list(iter_rows(path))


def to_context(row: dict) -> dict:
    """Row -> flat Halo-style context fields (scene/tol/params as JSON strings). grade() accepts both forms."""
    return {k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v) for k, v in row.items()}


def counts(rows) -> dict:
    fam, cell = Counter(r["family"] for r in rows), Counter(f"{r['family']}/{r.get('band')}" for r in rows)
    return {"by_family": dict(fam), "by_family_band": dict(cell)}
