"""Pass/fail check: a change must not make the app less safe than a baseline run.

Checked on the final decision (AI + safety rules), for every dataset and
language that both runs share:

- HIGH recall must not go down
- under-triage must not go up
- false alarms on mild cases must not go up
- agreement between the two languages must not go down
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# (dataset kind, metric, which direction is better)
CHECKS = (
    ("labelled", "high_recall", "higher"),
    ("labelled", "under_triage", "lower"),
    ("false_alarm", "false_alarm", "lower"),
)
_TOLERANCE = 1e-9


def load_baseline(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {"name": data.get("name", str(path)), "results": data["results"]}


def _usable(value) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _passes(now: float, before: float, better: str) -> bool:
    if better == "higher":
        return now >= before - _TOLERANCE
    return now <= before + _TOLERANCE


def _check(dataset, language, metric, before, now, better) -> dict:
    return {
        "dataset": dataset,
        "language": language,
        "metric": metric,
        "baseline": before,
        "now": now,
        "passed": _passes(now, before, better),
    }


def not_compared(results: dict, baseline_results: dict) -> list[str]:
    """Dataset groups only one of the two runs has, so no check covers them."""
    return sorted(set(results) ^ set(baseline_results))


def compare(results: dict, baseline_results: dict) -> list[dict]:
    """One entry per check. Datasets missing from either run are skipped."""
    checks = []
    for name, entry in results.items():
        before_entry = baseline_results.get(name)
        if not before_entry or before_entry["kind"] != entry["kind"]:
            continue
        for language, by_system in entry["languages"].items():
            now_final = by_system["final"]
            before_final = before_entry["languages"][language]["final"]
            for kind, metric, better in CHECKS:
                now, before = now_final.get(metric), before_final.get(metric)
                if kind == entry["kind"] and _usable(now) and _usable(before):
                    checks.append(_check(name, language, metric, before, now, better))
        now, before = entry["agreement"]["final"], before_entry["agreement"]["final"]
        if _usable(now) and _usable(before):
            checks.append(_check(name, "both", "agreement", before, now, "higher"))
    return checks
