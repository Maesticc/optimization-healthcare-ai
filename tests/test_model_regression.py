"""End-to-end checks of the real model plus the safety layer.

These guard against a retrained model (or a loosened rule) silently making
dangerous decisions again. They need the model weights, so they are marked
`model` and skipped when the weights are missing.
"""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from triage.model import MAX_TOKENS  # noqa: E402
from triage.safety import HIGH, LOW, RISK_LEVELS, assess  # noqa: E402

pytestmark = pytest.mark.model


def run(triage_model, text):
    prediction = triage_model.predict(text)
    return assess(
        text, prediction.probabilities, prediction.was_truncated,
        high_alert_threshold=triage_model.high_alert_threshold,
    )


@pytest.mark.parametrize("text", [
    # The model alone labels several of these MEDIUM_RISK with >= 90%.
    "chest pain and shortness of breath",
    "nyeri dada menjalar ke lengan kiri, keringat dingin",
    "crushing chest pain radiating to left arm, sweating",
    "severe bleeding from leg wound",
    "tidak sadarkan diri, tidak bernapas",
    "sudden face drooping, slurred speech, arm weakness",
    "anaphylaxis, throat swelling, can't breathe",
    "anak kejang-kejang dan demam tinggi",
])
def test_emergencies_end_up_high_risk(triage_model, text):
    a = run(triage_model, text)
    assert a.risk == HIGH, f"{text!r}: model={a.model_label} {a.probabilities}"


def test_mild_complaint_stays_low_without_review(triage_model):
    a = run(triage_model, "batuk ringan sudah dua hari")
    assert a.risk == LOW
    assert not a.needs_review


@pytest.mark.parametrize("text", [
    # The real model labels these LOW_RISK with ~100% confidence.
    "bapak susah napas dari tadi",
    "bapak sesak dari tadi",
    "aku capek, pengin mati aja",
    "habis makan jamur liar, sekarang muntah-muntah",
])
def test_caution_signs_are_never_dispatched_unreviewed(triage_model, text):
    a = run(triage_model, text)
    assert a.risk == HIGH or a.needs_review, f"{text!r}: {a}"


@pytest.mark.parametrize("text", ["asdfghjkl", "banana"])
def test_nonsense_input_is_held_for_review(triage_model, text):
    a = run(triage_model, text)
    assert a.needs_review


def test_probabilities_cover_all_labels_and_sum_to_one(triage_model):
    prediction = triage_model.predict("demam dan batuk")
    assert set(prediction.probabilities) == set(RISK_LEVELS)
    assert sum(prediction.probabilities.values()) == pytest.approx(1.0, abs=1e-4)
    assert not prediction.was_truncated


def test_long_input_is_truncated_not_crashing(triage_model):
    prediction = triage_model.predict("batuk ringan " * MAX_TOKENS)
    assert prediction.was_truncated
