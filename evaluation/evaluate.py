"""Run the triage model and the safety layer over the bilingual test set.

Run from the repository root:

    python -m evaluation.evaluate
    python -m evaluation.evaluate --datasets vignettes --limit 20
    python -m evaluation.evaluate --model path/to/other_model --name other-model
    python -m evaluation.evaluate --name new-rules \
        --compare evaluation/results/<baseline>/metrics.json

KTAS and Symptom2Disease are each reported as a dev and a test group
(ktas-dev, ktas-test, symptom2disease-dev, symptom2disease-test). Only look at
the dev groups when deciding what to change; the test groups show whether it
helped.

With --compare, the run also checks that nothing got less safe than the
baseline (see gate.py) and exits with status 1 if a check fails.

Each run writes `evaluation/results/<name>/`:

- `report.md`: the summary tables, also printed
- `metrics.json`: every number in machine-readable form
- `predictions.csv`: one row per case and language, for error analysis
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

from evaluation import gate as gate_check
from evaluation import metrics
from evaluation.datasets import DATASETS, LANGUAGES, NOT_HIGH, Case, load_dataset, write_csv
from triage.safety import HIGH, LOW, MEDIUM, RISK_LEVELS, Assessment, assess

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "finished_triage_model"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# "ai" is the model's own top label; "final" adds the safety rules, as in the app.
SYSTEMS = {"ai": "AI only", "final": "AI + safety rules"}

PREDICTION_COLUMNS = [
    "dataset", "split", "case_id", "language", "label", "text",
    "ai_label", "ai_confidence", "p_high", "final", "needs_review",
    "red_flags", "caution_flags", "truncated",
]


def risk_of(assessment: Assessment, system: str) -> str:
    return assessment.model_label if system == "ai" else assessment.risk


def group_of(case: Case) -> str:
    """Report name: the dataset, plus its split when it has one (ktas-dev)."""
    split = case.extra.get("split")
    return f"{case.dataset}-{split}" if split else case.dataset


def assess_texts(model, texts: list[str], progress: bool = True) -> dict[str, Assessment]:
    """Assess every distinct text once, with the model's own HIGH alert threshold."""
    unique = list(dict.fromkeys(texts))
    assessments = {}
    start = time.time()
    for done, text in enumerate(unique, start=1):
        prediction = model.predict(text)
        assessments[text] = assess(
            text, prediction.probabilities, prediction.was_truncated,
            high_alert_threshold=model.high_alert_threshold,
        )
        if progress and (done % 200 == 0 or done == len(unique)):
            print(f"  {done}/{len(unique)} texts ({time.time() - start:.0f}s)", flush=True)
    return assessments


def evaluate(cases: list[Case], assessments: dict[str, Assessment]) -> dict:
    """Metrics per dataset group, language and system, plus cross-language agreement."""
    results = {}
    for name in dict.fromkeys(group_of(case) for case in cases):
        subset = [case for case in cases if group_of(case) == name]
        false_alarm_set = subset[0].label == NOT_HIGH
        entry = {
            "cases": len(subset),
            "kind": "false_alarm" if false_alarm_set else "labelled",
            "languages": {},
            "agreement": {},
        }
        for language in LANGUAGES:
            entry["languages"][language] = {}
            for system in SYSTEMS:
                predicted = [risk_of(assessments[c.texts[language]], system) for c in subset]
                if false_alarm_set:
                    result = metrics.false_alarm_metrics(predicted)
                else:
                    result = metrics.labelled_metrics([c.label for c in subset], predicted)
                entry["languages"][language][system] = result
        for system in SYSTEMS:
            entry["agreement"][system] = metrics.agreement(
                [risk_of(assessments[c.texts["indonesian"]], system) for c in subset],
                [risk_of(assessments[c.texts["english"]], system) for c in subset],
            )
        if not false_alarm_set:
            entry["text_only_ceiling"] = {
                language: metrics.text_only_ceiling(
                    [c.texts[language] for c in subset], [c.label for c in subset]
                )
                for language in LANGUAGES
            }
        results[name] = entry
    return results


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def pct(value: float | None) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.0%}"


def both(by_system: dict, key: str) -> str:
    return f"{pct(by_system['ai'][key])} / {pct(by_system['final'][key])}"


def missed(result: dict) -> int:
    return result["confusion"][HIGH][MEDIUM] + result["confusion"][HIGH][LOW]


def render_gate(gate: dict) -> list[str]:
    checks = gate["checks"]
    failed = [c for c in checks if not c["passed"]]
    changed = [c for c in checks if not c["passed"] or abs(c["now"] - c["baseline"]) > 1e-9]
    lines = [
        f"## Gate vs `{gate['baseline']}`: {'PASSED' if not failed else 'FAILED'}",
        "",
        f"{len(checks) - len(failed)} of {len(checks)} checks passed. On the final decision, "
        "HIGH recall and agreement must not go down, and under-triage and false alarms "
        "must not go up, for every dataset and language.",
        "",
    ]
    if gate.get("not_compared"):
        lines += [
            "Not compared, because only one of the two runs has them: "
            + ", ".join(gate["not_compared"]) + ".",
            "",
        ]
    if not changed:
        return lines + ["No checked metric changed.", ""]
    lines += [
        "| Dataset | Language | Metric | Baseline | Now | Result |",
        "|---|---|---|---|---|---|",
    ]
    for c in changed:
        lines.append(
            f"| {c['dataset']} | {c['language']} | {c['metric']} | {pct(c['baseline'])} "
            f"| {pct(c['now'])} | {'ok' if c['passed'] else '**FAIL**'} |"
        )
    return lines + [""]


def render_report(results: dict, header: dict, gate: dict | None = None) -> str:
    lines = [
        f"# Evaluation: {header['name']}",
        "",
        f"- Model: `{header['model']}`, HIGH alert threshold {pct(header['high_alert_threshold'])}",
        f"- Date: {header['date']}",
        f"- Code version: `{header['commit']}`",
        "- Cases: " + ", ".join(f"{name} {r['cases']}" for name, r in results.items()),
        "",
        "Each cell shows **AI only / AI + safety rules**. The second number is what the app shows.",
        "",
    ]
    if gate:
        lines += render_gate(gate)

    labelled = {n: r for n, r in results.items() if r["kind"] == "labelled"}
    if labelled:
        lines += [
            "## Cases with an expected risk level",
            "",
            "| Dataset | Language | Cases | HIGH recall | 95% CI (final) | Missed emergencies "
            "| Accuracy | Under-triage | Over-triage |",
            "|---|---|---:|---|---|---|---|---|---|",
        ]
        for name, r in labelled.items():
            for language in LANGUAGES:
                e = r["languages"][language]
                low, high = e["final"]["high_recall_ci"]
                lines.append(
                    f"| {name} | {language} | {e['final']['n']} | {both(e, 'high_recall')} "
                    f"| {pct(low)}-{pct(high)} | {missed(e['ai'])} / {missed(e['final'])} "
                    f"| {both(e, 'accuracy')} | {both(e, 'under_triage')} | {both(e, 'over_triage')} |"
                )
        lines.append("")

    false_alarm = {n: r for n, r in results.items() if r["kind"] == "false_alarm"}
    if false_alarm:
        lines += [
            "## Mild cases that must not be rated HIGH",
            "",
            "| Dataset | Language | Cases | Rated HIGH (false alarm) | Final: HIGH / MEDIUM / LOW |",
            "|---|---|---:|---|---|",
        ]
        for name, r in false_alarm.items():
            for language in LANGUAGES:
                e = r["languages"][language]
                counts = e["final"]["predicted"]
                lines.append(
                    f"| {name} | {language} | {e['final']['n']} | {both(e, 'false_alarm')} "
                    f"| {counts[HIGH]} / {counts[MEDIUM]} / {counts[LOW]} |"
                )
        lines.append("")

    lines += [
        "## Same risk level in both languages",
        "",
        "| Dataset | Agreement |",
        "|---|---|",
    ]
    for name, r in results.items():
        lines.append(f"| {name} | {pct(r['agreement']['ai'])} / {pct(r['agreement']['final'])} |")
    lines.append("")

    for name, r in labelled.items():
        ceiling = r["text_only_ceiling"]
        if min(ceiling.values()) < 1:
            lines += [
                f"Text-only ceiling for {name}: no text classifier can exceed "
                f"{pct(ceiling['indonesian'])} accuracy (Indonesian) or {pct(ceiling['english'])} "
                "(English), because identical texts carry different expected levels.",
                "",
            ]

    lines += ["## Confusion matrices (AI + safety rules)", ""]
    for name, r in labelled.items():
        for language in LANGUAGES:
            confusion = r["languages"][language]["final"]["confusion"]
            lines += [
                f"**{name}, {language}** (rows: expected, columns: rated)",
                "",
                "| | HIGH | MEDIUM | LOW |",
                "|---|---:|---:|---:|",
            ]
            for expected in RISK_LEVELS:
                row = confusion[expected]
                lines.append(
                    f"| {expected.split('_')[0]} | {row[HIGH]} | {row[MEDIUM]} | {row[LOW]} |"
                )
            lines.append("")

    lines += [
        "## How to read this",
        "",
        "- **HIGH recall**: share of real emergencies rated HIGH_RISK. The most important number.",
        "- **Missed emergencies**: expected HIGH but rated MEDIUM or LOW.",
        "- **Under-/over-triage**: rated less / more urgent than expected, over all cases.",
        "- **False alarm**: a mild case rated HIGH_RISK.",
        "- **Agreement**: the same case got the same level in Indonesian and English.",
        "- KTAS labels come from triage experts who also saw vital signs, which the text does not "
        "contain. Vignette labels are drafts that still need clinician review.",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Output files
# --------------------------------------------------------------------------


def prediction_rows(cases: list[Case], assessments: dict[str, Assessment]) -> list[dict]:
    rows = []
    for case in cases:
        for language in LANGUAGES:
            text = case.texts[language]
            a = assessments[text]
            rows.append({
                "dataset": case.dataset,
                "split": case.extra.get("split", ""),
                "case_id": case.case_id,
                "language": language,
                "label": case.label,
                "text": text,
                "ai_label": a.model_label,
                "ai_confidence": f"{a.model_confidence:.3f}",
                "p_high": f"{a.probabilities[HIGH]:.3f}",
                "final": a.risk,
                "needs_review": a.needs_review,
                "red_flags": "; ".join(a.red_flags),
                "caution_flags": "; ".join(a.caution_flags),
                "truncated": a.was_truncated,
            })
    return rows


def without_nan(value):
    """JSON has no NaN: turn it into null."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: without_nan(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [without_nan(item) for item in value]
    return value


def code_version() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        # Earlier results waiting to be committed do not change the code.
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", ".", ":(exclude)evaluation/results"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit} + uncommitted changes" if dirty else commit


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the triage model on the bilingual test set."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="model directory (default: finished_triage_model)")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--limit", type=int,
                        help="use only the first N cases of each dataset, for a quick check")
    parser.add_argument("--name", help="results folder name (default: <date>_<model folder>)")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--compare", type=Path, metavar="METRICS_JSON",
                        help="baseline run's metrics.json; fail if anything got less safe")
    parser.add_argument("--quiet", action="store_true", help="no progress output or printed report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    cases: list[Case] = []
    for name in args.datasets:
        subset = load_dataset(name)
        cases += subset[: args.limit] if args.limit else subset

    from triage.model import TriageModel  # loads PyTorch, so only import when running

    if not args.quiet:
        print(f"Loading model from {args.model} ...")
    model = TriageModel(args.model)
    texts = [case.texts[language] for case in cases for language in LANGUAGES]
    if not args.quiet:
        print(f"Assessing {len(set(texts))} distinct texts from {len(cases)} cases ...")
    assessments = assess_texts(model, texts, progress=not args.quiet)
    results = evaluate(cases, assessments)

    name = args.name or f"{date.today().isoformat()}_{args.model.resolve().name}"
    header = {
        "name": name,
        "model": args.model.resolve().name,
        "high_alert_threshold": model.high_alert_threshold,
        "date": date.today().isoformat(),
        "commit": code_version(),
        "limit": args.limit,
    }
    gate = None
    if args.compare:
        baseline = gate_check.load_baseline(args.compare)
        checks = gate_check.compare(results, baseline["results"])
        gate = {
            "baseline": baseline["name"],
            "passed": all(check["passed"] for check in checks),
            "checks": checks,
            "not_compared": gate_check.not_compared(results, baseline["results"]),
        }
    report = render_report(results, header, gate)

    out_dir = args.output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps(without_nan({**header, "results": results, "gate": gate}), indent=2),
        encoding="utf-8",
    )
    write_csv(out_dir / "predictions.csv", prediction_rows(cases, assessments), PREDICTION_COLUMNS)

    if not args.quiet:
        print()
        print(report)
        print(f"Saved to {out_dir}")
    if gate and not gate["passed"]:
        raise SystemExit(f"Gate failed against {gate['baseline']}: see {out_dir / 'report.md'}")
    return out_dir


if __name__ == "__main__":
    main()
