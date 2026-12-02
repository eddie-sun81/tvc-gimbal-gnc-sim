"""Tiny helpers so every stage writes its slice of results/summary_metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SUMMARY = RESULTS / "summary_metrics.json"


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o


def update_summary(section: str, data: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    cur = json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}
    cur[section] = _clean(data)
    SUMMARY.write_text(json.dumps(cur, indent=2))


def load_summary() -> dict:
    return json.loads(SUMMARY.read_text())
