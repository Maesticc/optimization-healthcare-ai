"""Metrics comparing predicted risk levels with the expected ones.

Pure Python, so they can be unit-tested without loading the model.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from triage.safety import HIGH, RISK_LEVELS, SEVERITY


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion (Wilson score interval)."""
    if total == 0:
        return (math.nan, math.nan)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half_width = (
        z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    )
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def _share(count: int, total: int) -> float:
    return count / total if total else math.nan


def labelled_metrics(gold: list[str], predicted: list[str]) -> dict:
    """Metrics for cases with a known risk level.

    `high_recall` is the share of real emergencies rated HIGH_RISK, the most
    important number for triage. Under-triage means rated less urgent than
    expected, over-triage more urgent.
    """
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted labels differ in length")
    n = len(gold)
    pairs = list(zip(gold, predicted))
    confusion = Counter(pairs)
    high_cases = sum(g == HIGH for g in gold)
    caught = confusion[(HIGH, HIGH)]
    return {
        "n": n,
        "accuracy": _share(sum(g == p for g, p in pairs), n),
        "high_cases": high_cases,
        "high_recall": _share(caught, high_cases),
        "high_recall_ci": wilson_interval(caught, high_cases),
        "under_triage": _share(sum(SEVERITY[p] < SEVERITY[g] for g, p in pairs), n),
        "over_triage": _share(sum(SEVERITY[p] > SEVERITY[g] for g, p in pairs), n),
        "confusion": {
            g: {p: confusion[(g, p)] for p in RISK_LEVELS} for g in RISK_LEVELS
        },
    }


def false_alarm_metrics(predicted: list[str]) -> dict:
    """Metrics for cases known not to be emergencies: any HIGH_RISK is a false alarm."""
    n = len(predicted)
    counts = Counter(predicted)
    return {
        "n": n,
        "false_alarm": _share(counts[HIGH], n),
        "false_alarm_ci": wilson_interval(counts[HIGH], n),
        "predicted": {level: counts[level] for level in RISK_LEVELS},
    }


def agreement(first: list[str], second: list[str]) -> float:
    """Share of paired predictions that are identical.

    Used with the same cases in two languages: a bilingual model should give
    both versions the same risk level.
    """
    if len(first) != len(second):
        raise ValueError("paired predictions differ in length")
    return _share(sum(a == b for a, b in zip(first, second)), len(first))


def text_only_ceiling(texts: list[str], gold: list[str]) -> float:
    """Best accuracy any text-only classifier could reach on these cases.

    Identical texts always get the same prediction, so each distinct text can
    at best match its most common expected label. KTAS assigns some identical
    complaints different levels based on vital signs, which caps accuracy.
    """
    by_text: dict[str, Counter] = defaultdict(Counter)
    for text, label in zip(texts, gold):
        by_text[" ".join(text.casefold().split())][label] += 1
    best = sum(counts.most_common(1)[0][1] for counts in by_text.values())
    return _share(best, len(gold))
