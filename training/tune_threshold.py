"""Choose a trained model's HIGH alert threshold, on ktas-dev only.

The safety layer raises a case to HIGH_RISK when the model gives HIGH_RISK at
least this probability (see triage/model_settings.py). A lower threshold
catches more emergencies and raises more mild cases by mistake.

This script runs the model over the KTAS development cases in both languages
and picks the highest threshold at which the final decision (model + safety
rules) still rates at least --target of the HIGH cases HIGH, in each language:
the fewest false alarms that meet the target. The value is saved in the model
folder, where the app and `python -m evaluation.evaluate` pick it up.

ktas-dev has about 120 HIGH cases, so the recall measured on it is uncertain
by several points; ktas-test then shows whether the target holds on unseen
cases. Never tune on ktas-test, Symptom2Disease or the vignettes.

Run from the repository root after training:

    python -m training.tune_threshold --model training/models/e5-small-yale-v2
    python -m training.tune_threshold --model ... --target 0.95 --dry-run
"""

from __future__ import annotations

import argparse
import math
from datetime import date
from pathlib import Path

from evaluation.datasets import LANGUAGES, Case, load_dataset
from training.arguments import fraction_up_to_one
from triage import model_settings
from triage.safety import HIGH, assess

DEFAULT_TARGET = 0.90
# From p(HIGH) = 0.5 up, HIGH is already the model's top label, so higher
# thresholds change nothing.
CANDIDATES = [step / 100 for step in range(1, 51)]

# One case in one language: (expected HIGH, rated HIGH without the probability
# alert, the model's p(HIGH)).
Row = tuple[bool, bool, float]


def dev_cases() -> list[Case]:
    return [case for case in load_dataset("ktas") if case.extra.get("split") == "dev"]


def score(model, cases: list[Case]) -> dict[str, list[Row]]:
    """Run the model and the rules once per text, without the probability alert."""
    rows: dict[str, list[Row]] = {language: [] for language in LANGUAGES}
    cache = {}
    for case in cases:
        for language in LANGUAGES:
            text = case.texts[language]
            if text not in cache:
                prediction = model.predict(text)
                without_alert = assess(
                    text, prediction.probabilities, prediction.was_truncated,
                    high_alert_threshold=math.inf,
                )
                cache[text] = (without_alert.risk == HIGH, prediction.probabilities[HIGH])
            rows[language].append((case.label == HIGH, *cache[text]))
    return rows


def rated_high(rated_high_without_alert: bool, p_high: float, threshold: float) -> bool:
    """The final decision at `threshold`: the alert only ever adds HIGH ratings."""
    return rated_high_without_alert or p_high >= threshold


def rates(rows: list[Row], threshold: float) -> tuple[float, float]:
    """(share of HIGH cases rated HIGH, share of other cases rated HIGH)."""
    high = [rated_high(r, p, threshold) for expected, r, p in rows if expected]
    other = [rated_high(r, p, threshold) for expected, r, p in rows if not expected]
    return sum(high) / len(high), sum(other) / len(other)


def choose_threshold(
    rows: dict[str, list[Row]], target: float, candidates: list[float] = CANDIDATES
) -> float | None:
    """The highest candidate that meets the target in every language, if any."""
    meeting = [
        threshold for threshold in candidates
        if all(rates(language_rows, threshold)[0] >= target for language_rows in rows.values())
    ]
    return max(meeting) if meeting else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="trained model folder")
    parser.add_argument("--target", type=fraction_up_to_one, default=DEFAULT_TARGET,
                        help="share of ktas-dev HIGH cases to rate HIGH, in each language")
    parser.add_argument("--dry-run", action="store_true", help="show the choice without saving it")
    args = parser.parse_args(argv)
    if not args.model.is_dir():
        parser.error(f"--model: no model folder at {args.model}")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    from triage.model import TriageModel  # loads PyTorch, so only import when running

    model = TriageModel(args.model)
    cases = dev_cases()
    print(f"Scoring {len(cases)} ktas-dev cases in {len(LANGUAGES)} languages ...", flush=True)
    rows = score(model, cases)
    threshold = choose_threshold(rows, args.target)
    if threshold is None:
        raise SystemExit(f"No threshold from {CANDIDATES[0]:.0%} up reaches {args.target:.0%}.")

    print(f"\nktas-dev, AI + safety rules (target: {args.target:.0%} of HIGH cases rated HIGH)\n")
    print("threshold | HIGH rated HIGH (ID / EN) | other cases rated HIGH (ID / EN)")
    for candidate in sorted({*CANDIDATES[4::5], threshold, model.high_alert_threshold}):
        caught = " / ".join(f"{rates(rows[lang], candidate)[0]:.0%}" for lang in LANGUAGES)
        raised = " / ".join(f"{rates(rows[lang], candidate)[1]:.0%}" for lang in LANGUAGES)
        marks = [m for m, v in (("chosen", threshold), ("current", model.high_alert_threshold))
                 if v == candidate]
        print(f"{candidate:>8.0%}  | {caught:<25} | {raised:<15} {', '.join(marks)}")

    settings = {
        "high_alert_threshold": threshold,
        "tuned_on": "ktas-dev",
        "target_high_recall": args.target,
        "dev_high_recall": {lang: round(rates(rows[lang], threshold)[0], 3) for lang in LANGUAGES},
        "dev_other_rated_high": {lang: round(rates(rows[lang], threshold)[1], 3)
                                 for lang in LANGUAGES},
        "date": date.today().isoformat(),
    }
    if args.dry_run:
        print(f"\nChosen: {threshold:.0%} (dry run, not saved)")
        return
    path = model_settings.write_settings(args.model, settings)
    print(f"\nChosen: {threshold:.0%}, saved to {path}")


if __name__ == "__main__":
    main()
