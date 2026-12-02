"""Training-data preparation, threshold tuning and command-line checks.
No downloaded data needed; only the train.py checks need PyTorch."""

import argparse
import math
from collections import defaultdict

import pytest

from evaluation.build.ktas import KTAS_TO_RISK
from evaluation.datasets import LANGUAGES, load_all, read_csv
from training import arguments, build_dataset, tune_threshold
from triage.safety import HIGH, LOW, MEDIUM, assess


def test_complaint_table_has_both_languages_for_every_used_category():
    rows = read_csv(build_dataset.COMPLAINTS)
    columns = [row["column"] for row in rows]
    assert len(columns) == len(set(columns)) == 200
    for row in rows:
        assert row["use"] in {"yes", "no"}
        if row["use"] == "yes":
            assert row["english"].strip() and row["indonesian"].strip()


def test_vague_categories_are_left_out():
    assert {"other", "medicalproblem"}.isdisjoint(build_dataset.read_complaints())


def test_render_gives_the_same_case_in_both_languages():
    en, idn = build_dataset.render(
        ["chest pain", "shortness of breath"], ["nyeri dada", "sesak napas"],
        template=6, relative=0,
    )
    assert en == "My father has chest pain and shortness of breath."
    assert idn == "Bapak saya mengalami nyeri dada dan sesak napas."


def test_every_template_renders_in_both_languages():
    for template in range(len(build_dataset.TEMPLATES)):
        en, idn = build_dataset.render(["cough"], ["batuk"], template, relative=1)
        assert "cough" in en.lower() and "batuk" in idn.lower()
        assert "{" not in en + idn


def test_templates_mix_short_and_long_sentences():
    lengths = [
        len(build_dataset.render(["cough"], ["batuk"], template, relative=0)[0])
        for template in range(len(build_dataset.TEMPLATES))
    ]
    assert min(lengths) < 10 and max(lengths) > 80


def test_esi_levels_map_like_ktas_levels_in_the_evaluation():
    assert build_dataset.ESI_TO_RISK == {str(level): risk for level, risk in KTAS_TO_RISK.items()}


# --------------------------------------------------------------------------
# Threshold tuning
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["batuk dan pilek", "nyeri dada sejak tadi"])
@pytest.mark.parametrize("probabilities", [
    {HIGH: 0.30, MEDIUM: 0.60, LOW: 0.10},
    {HIGH: 0.10, MEDIUM: 0.20, LOW: 0.70},
    {HIGH: 0.60, MEDIUM: 0.30, LOW: 0.10},
])
@pytest.mark.parametrize("threshold", [0.05, 0.25, 0.5])
def test_tuning_shortcut_matches_the_safety_layer(text, probabilities, threshold):
    without_alert = assess(text, probabilities, high_alert_threshold=math.inf).risk == HIGH
    final = assess(text, probabilities, high_alert_threshold=threshold).risk == HIGH
    assert tune_threshold.rated_high(without_alert, probabilities[HIGH], threshold) == final


def rows(high_cases, other_cases=(0.0,)):
    """Rows for cases the rules do not already rate HIGH, by p(HIGH)."""
    return [(True, False, p) for p in high_cases] + [(False, False, p) for p in other_cases]


def test_chosen_threshold_meets_the_target_in_every_language():
    data = {
        "indonesian": rows([0.9, 0.4, 0.3, 0.2, 0.1]),
        "english": rows([0.9, 0.4, 0.35, 0.3, 0.1]),
    }
    # 4 of 5 HIGH cases: Indonesian needs 20% or lower, English 30% or lower.
    assert tune_threshold.choose_threshold(data, target=0.8) == 0.2


def test_cases_the_rules_rate_high_count_at_any_threshold():
    data = {"indonesian": [(True, True, 0.0), (True, False, 0.3), (False, False, 0.2)]}
    assert tune_threshold.choose_threshold(data, target=1.0) == 0.3
    assert tune_threshold.rates(data["indonesian"], 0.5) == (0.5, 0.0)
    assert tune_threshold.rates(data["indonesian"], 0.2) == (1.0, 1.0)


def test_no_threshold_when_the_target_cannot_be_met():
    data = {"english": rows([0.001, 0.9])}
    assert tune_threshold.choose_threshold(data, target=1.0) is None


# --------------------------------------------------------------------------
# Command-line checks: a wrong value fails at once, before any work is done
# --------------------------------------------------------------------------

@pytest.mark.parametrize("argv", [
    ["--per-label", "0"],
    ["--per-label", "abc"],
    ["--val-share", "0"],
    ["--val-share", "1"],
    ["--val-share", "nan"],
    ["--story-repeats", "-1"],
])
def test_build_dataset_rejects_bad_values(argv):
    with pytest.raises(SystemExit):
        build_dataset.parse_args(argv)


def test_build_dataset_defaults_are_valid():
    args = build_dataset.parse_args([])
    assert (args.per_label, args.val_share, args.story_repeats) == (8000, 0.05, 4)


def test_validation_split_keeps_both_sets():
    assert build_dataset.validation_count(24000, 0.05) == 1200
    for visits, share in [(3, 0.05), (10, 0.99)]:
        with pytest.raises(SystemExit):
            build_dataset.validation_count(visits, share)


@pytest.mark.parametrize("check, text", [
    (arguments.positive_int, "0"),
    (arguments.positive_int, "1.5"),
    (arguments.open_fraction, "1"),
    (arguments.open_fraction, "inf"),
    (arguments.fraction_up_to_one, "0"),
    (arguments.fraction_up_to_one, "1.01"),
    (arguments.int_between(16, 512), "8"),
    (arguments.int_between(16, 512), "600"),
])
def test_out_of_range_values_are_refused(check, text):
    with pytest.raises(argparse.ArgumentTypeError):
        check(text)


@pytest.mark.parametrize("name", ["e5-small-yale-v2", "run_1.2"])
def test_plain_model_names_are_accepted(name):
    assert arguments.folder_name(name) == name


@pytest.mark.parametrize("name", [
    "", "..", "../v2", "a/b", "a\\b", "C:v2", "/tmp/v2", "v2.", " v2", "x" * 101,
])
def test_model_names_that_are_paths_are_refused(name):
    with pytest.raises(argparse.ArgumentTypeError):
        arguments.folder_name(name)


def test_an_existing_model_is_only_replaced_when_asked(tmp_path):
    (tmp_path / "v2").mkdir()
    with pytest.raises(SystemExit):
        arguments.new_model_dir(tmp_path, "v2", overwrite=False)
    assert arguments.new_model_dir(tmp_path, "v2", overwrite=True) == tmp_path / "v2"
    assert arguments.new_model_dir(tmp_path, "v3", overwrite=False) == tmp_path / "v3"


@pytest.mark.parametrize("target", ["0", "1.5", "abc"])
def test_tune_threshold_rejects_a_bad_target(tmp_path, target):
    with pytest.raises(SystemExit):
        tune_threshold.parse_args(["--model", str(tmp_path), "--target", target])


def test_tune_threshold_needs_an_existing_model(tmp_path):
    with pytest.raises(SystemExit):
        tune_threshold.parse_args(["--model", str(tmp_path / "missing")])
    assert tune_threshold.parse_args(["--model", str(tmp_path), "--target", "1"]).target == 1.0


@pytest.mark.parametrize("argv", [
    ["--name", "v2", "--epochs", "0"],
    ["--name", "v2", "--batch-size", "0"],
    ["--name", "v2", "--lr", "0"],
    ["--name", "v2", "--max-length", "1000"],
    ["--name", "v2", "--limit", "0"],
    ["--name", "../v2"],
])
def test_train_rejects_bad_values(argv):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from training import train

    with pytest.raises(SystemExit):
        train.parse_args(argv)


# --------------------------------------------------------------------------
# Hand-written stories
# --------------------------------------------------------------------------

def test_every_story_topic_has_a_mild_an_urgent_and_an_emergency_version():
    stories = build_dataset.read_stories()
    assert len({story["story_id"] for story in stories}) == len(stories)
    by_topic = defaultdict(list)
    for story in stories:
        assert story["english"].strip() and story["indonesian"].strip()
        by_topic[story["topic"]].append(story["label"])
    assert all(sorted(labels) == sorted([HIGH, MEDIUM, LOW]) for labels in by_topic.values())


def test_stories_never_repeat_an_evaluation_case():
    def normal(text):
        return " ".join(text.casefold().split())

    evaluation = {normal(case.texts[language]) for case in load_all() for language in LANGUAGES}
    for story in build_dataset.read_stories():
        for language in LANGUAGES:
            assert normal(story[language]) not in evaluation, story["story_id"]


def test_story_rows_keep_whole_topics_out_of_training():
    stories = [
        {"story_id": f"{topic}-{label}", "topic": topic, "label": label,
         "english": "e", "indonesian": "i"}
        for topic in "abcdefghijkl" for label in (LOW, MEDIUM, HIGH)
    ]
    train, val = build_dataset.story_rows(stories, repeats=3, seed=1)
    val_topics = {row["visit_id"].split("-")[0] for row in val}
    train_topics = {row["visit_id"].split("-")[0] for row in train}
    assert val_topics and not val_topics & train_topics
    # repeats x languages x levels x topics
    assert len(train) == 3 * 2 * 3 * len(train_topics)
    assert build_dataset.story_rows(stories, repeats=0, seed=1) == ([], [])
