"""The bilingual test set in evaluation/ and its metrics.

The data and metric checks run without PyTorch, so they run in CI. The
end-to-end run needs the real model.
"""

import json
from collections import Counter

import pytest

from evaluation import datasets, gate, metrics
from evaluation.build import symptom2disease
from evaluation.datasets import DATASETS, LANGUAGES, NOT_HIGH, cases_path, load_dataset, read_csv
from helpers import requires_model
from triage.safety import HIGH, LOW, MEDIUM

# --------------------------------------------------------------------------
# Dataset files
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_every_case_has_both_languages(name):
    cases = load_dataset(name)
    assert cases
    for case in cases:
        assert set(case.texts) == set(LANGUAGES)
        assert all(case.texts.values())


def test_ktas_keeps_every_record_and_maps_expert_levels():
    cases = load_dataset("ktas")
    assert len(cases) == 1267
    levels = Counter(case.extra["ktas_expert"] for case in cases)
    assert levels == {"1": 26, "2": 220, "3": 487, "4": 459, "5": 75}
    expected = {"1": HIGH, "2": HIGH, "3": MEDIUM, "4": LOW, "5": LOW}
    assert all(case.label == expected[case.extra["ktas_expert"]] for case in cases)


def test_ktas_split_never_puts_the_same_text_in_dev_and_test():
    cases = load_dataset("ktas")
    by_split = {"dev": [], "test": []}
    for case in cases:
        by_split[case.extra["split"]].append(case)
    for language in LANGUAGES:
        dev = {c.texts[language].casefold() for c in by_split["dev"]}
        test = {c.texts[language].casefold() for c in by_split["test"]}
        assert not dev & test
    for split_cases in by_split.values():
        assert sum(c.label == HIGH for c in split_cases) >= 100


def test_symptom2disease_is_a_balanced_sample_of_mild_conditions():
    cases = load_dataset("symptom2disease")
    assert all(case.label == NOT_HIGH for case in cases)
    per_group = Counter((case.extra["condition"], case.extra["split"]) for case in cases)
    assert set(per_group) == {
        (condition, split)
        for condition in symptom2disease.MILD_CONDITIONS
        for split in ("dev", "test")
    }
    assert set(per_group.values()) == {symptom2disease.PER_CONDITION}


def test_symptom2disease_dev_never_repeats_a_test_description():
    cases = load_dataset("symptom2disease")
    for language in LANGUAGES:
        texts = {
            split: {" ".join(c.texts[language].casefold().split())
                    for c in cases if c.extra["split"] == split}
            for split in ("dev", "test")
        }
        assert not texts["dev"] & texts["test"]


def test_vignettes_cover_every_risk_level():
    cases = load_dataset("vignettes")
    assert Counter(case.label for case in cases) == {HIGH: 20, MEDIUM: 20, LOW: 20}
    assert {case.extra["status"] for case in cases} <= {"draft", "reviewed"}


def _as_strings(rows):
    return [{key: str(value) for key, value in row.items()} for row in rows]


def test_symptom2disease_cases_match_a_fresh_build():
    rows = symptom2disease.build_rows(
        symptom2disease.read_source(), symptom2disease.read_translations()
    )
    assert _as_strings(rows) == read_csv(cases_path("symptom2disease"))


def test_ktas_cases_match_a_fresh_build():
    pytest.importorskip("openpyxl")
    from evaluation.build import ktas

    rows = ktas.build_rows(ktas.read_source(), ktas.read_translations())
    assert _as_strings(rows) == read_csv(cases_path("ktas"))


@pytest.mark.parametrize(
    "rows, problem",
    [
        (["v1,URGENT,teks,text"], "unknown label"),
        (["v1,LOW_RISK,,text"], "no indonesian text"),
        (["v1,LOW_RISK,a,b", "v1,HIGH_RISK,c,d"], "duplicate case_id"),
        (["v1,LOW_RISK,a,b", "v2,NOT_HIGH,c,d"], "mixes NOT_HIGH"),
    ],
)
def test_malformed_cases_are_rejected(tmp_path, monkeypatch, rows, problem):
    folder = tmp_path / "vignettes"
    folder.mkdir()
    (folder / "cases.csv").write_text(
        "\n".join(["case_id,label,indonesian,english", *rows]) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(datasets, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match=problem):
        load_dataset("vignettes")


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def test_labelled_metrics_count_missed_emergencies_and_triage_errors():
    result = metrics.labelled_metrics(
        gold=[HIGH, HIGH, MEDIUM, LOW], predicted=[HIGH, LOW, HIGH, LOW]
    )
    assert result["accuracy"] == 0.5
    assert result["high_recall"] == 0.5
    assert result["under_triage"] == 0.25
    assert result["over_triage"] == 0.25
    assert result["confusion"][HIGH][LOW] == 1


def test_false_alarm_metrics():
    result = metrics.false_alarm_metrics([HIGH, MEDIUM, LOW, LOW])
    assert result["false_alarm"] == 0.25
    assert result["predicted"] == {HIGH: 1, MEDIUM: 1, LOW: 2}


def test_wilson_interval_matches_known_values():
    low, high = metrics.wilson_interval(8, 10)
    assert low == pytest.approx(0.490, abs=0.001)
    assert high == pytest.approx(0.943, abs=0.001)


def test_agreement_between_languages():
    assert metrics.agreement([HIGH, LOW, LOW], [HIGH, MEDIUM, LOW]) == pytest.approx(2 / 3)


def test_text_only_ceiling_counts_conflicting_labels_for_the_same_text():
    texts = ["chest pain", "Chest  pain", "cough"]
    assert metrics.text_only_ceiling(texts, [HIGH, MEDIUM, LOW]) == pytest.approx(2 / 3)


# --------------------------------------------------------------------------
# Gate
# --------------------------------------------------------------------------


def _labelled(recall, under, agreement=0.6):
    final = {"high_recall": recall, "under_triage": under}
    return {
        "kind": "labelled",
        "languages": {language: {"final": final} for language in LANGUAGES},
        "agreement": {"final": agreement},
    }


def _false_alarm(rate, agreement=0.6):
    return {
        "kind": "false_alarm",
        "languages": {language: {"final": {"false_alarm": rate}} for language in LANGUAGES},
        "agreement": {"final": agreement},
    }


def test_gate_passes_when_nothing_gets_less_safe():
    before = {"ktas-test": _labelled(0.3, 0.2), "symptom2disease": _false_alarm(0.5)}
    now = {"ktas-test": _labelled(0.5, 0.1), "symptom2disease": _false_alarm(0.5)}
    checks = gate.compare(now, before)
    assert len(checks) == 8
    assert all(check["passed"] for check in checks)


def test_gate_fails_on_lower_recall_more_false_alarms_or_less_agreement():
    before = {"ktas-test": _labelled(0.5, 0.1), "symptom2disease": _false_alarm(0.3)}
    now = {
        "ktas-test": _labelled(0.4, 0.1),
        "symptom2disease": _false_alarm(0.35, agreement=0.5),
    }
    failed = {
        (check["dataset"], check["metric"])
        for check in gate.compare(now, before)
        if not check["passed"]
    }
    assert failed == {
        ("ktas-test", "high_recall"),
        ("symptom2disease", "false_alarm"),
        ("symptom2disease", "agreement"),
    }


def test_gate_skips_missing_datasets_and_missing_values():
    before = {"ktas-test": _labelled(None, 0.1)}
    now = {"ktas-test": _labelled(0.5, 0.1), "vignettes": _labelled(0.9, 0.0)}
    checked = {(c["dataset"], c["metric"]) for c in gate.compare(now, before)}
    assert checked == {("ktas-test", "under_triage"), ("ktas-test", "agreement")}
    # Skipped datasets are named, so a renamed group cannot drop out unnoticed.
    assert gate.not_compared(now, before) == ["vignettes"]


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------


@requires_model
@pytest.mark.model
def test_evaluation_runs_end_to_end(tmp_path):
    pytest.importorskip("torch")
    from evaluation import evaluate

    out = evaluate.main(
        ["--limit", "3", "--name", "smoke", "--output-dir", str(tmp_path), "--quiet"]
    )
    assert {path.name for path in out.iterdir()} == {
        "report.md", "metrics.json", "predictions.csv",
    }
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    groups = set(saved["results"])
    assert "vignettes" in groups
    assert groups <= {
        "ktas-dev", "ktas-test", "symptom2disease-dev", "symptom2disease-test", "vignettes",
    }

    # The same model against its own results passes the gate.
    again = evaluate.main([
        "--limit", "3", "--name", "again", "--output-dir", str(tmp_path), "--quiet",
        "--compare", str(out / "metrics.json"),
    ])
    rerun = json.loads((again / "metrics.json").read_text(encoding="utf-8"))
    assert rerun["gate"]["passed"]
