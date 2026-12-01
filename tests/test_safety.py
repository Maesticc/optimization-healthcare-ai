import pytest

from triage.safety import (
    CONFIDENCE_THRESHOLD,
    HIGH,
    HIGH_ALERT_THRESHOLD,
    LOW,
    MEDIUM,
    assess,
    find_red_flags,
    input_error,
)


def probs(high=0.0, medium=0.0, low=0.0):
    return {HIGH: high, MEDIUM: medium, LOW: low}


# --------------------------------------------------------------------------
# Red flags
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    # Cardiac: the model misses these (MEDIUM_RISK at 90-100% confidence).
    ("chest pain and shortness of breath", "chest pain / nyeri dada"),
    ("nyeri dada menjalar ke lengan kiri, keringat dingin", "chest pain / nyeri dada"),
    ("sakit di dada sejak tadi pagi", "chest pain / nyeri dada"),
    ("dada terasa berat seperti ditekan", "chest pain / nyeri dada"),
    ("Crushing CHEST PRESSURE", "chest pain / nyeri dada"),
    ("pain in the chest radiating to jaw", "chest pain / nyeri dada"),
    # Breathing
    ("tidak sadarkan diri, tidak bernapas", "not breathing / gagal napas"),
    ("pasien tidak bisa bernafas", "not breathing / gagal napas"),
    ("sesak napas berat", "not breathing / gagal napas"),
    ("he is not breathing", "not breathing / gagal napas"),
    ("I can't breathe", "not breathing / gagal napas"),
    ("bibir membiru", "not breathing / gagal napas"),
    # Consciousness
    ("tidak sadarkan diri", "unconscious / tidak sadar"),
    ("tiba-tiba pingsan di kantor", "unconscious / tidak sadar"),
    ("found unresponsive on the floor", "unconscious / tidak sadar"),
    # Stroke
    ("wajah mencong dan bicara pelo", "stroke signs / tanda stroke"),
    ("lemah separuh badan mendadak", "stroke signs / tanda stroke"),
    ("sudden face drooping, slurred speech", "stroke signs / tanda stroke"),
    # Bleeding
    ("pendarahan hebat dari kaki", "severe bleeding / perdarahan hebat"),
    ("perdarahan tidak mau berhenti", "severe bleeding / perdarahan hebat"),
    ("severe bleeding from leg wound", "severe bleeding / perdarahan hebat"),
    ("muntah darah sejak pagi", "severe bleeding / perdarahan hebat"),
    # Others
    ("anak kejang-kejang", "seizure / kejang"),
    ("having a seizure", "seizure / kejang"),
    ("tenggorokan bengkak setelah makan udang", "anaphylaxis / alergi berat"),
    ("throat swelling after bee sting", "anaphylaxis / alergi berat"),
    ("overdosis obat tidur", "poisoning / overdosis"),
    ("keracunan pestisida", "poisoning / overdosis"),
    ("ingin bunuh diri", "self-harm / bunuh diri"),
    ("luka tusuk di perut", "penetrating trauma / luka tembus"),
])
def test_red_flags_detected(text, expected):
    assert expected in find_red_flags(text)


@pytest.mark.parametrize("text", [
    "batuk ringan sudah dua hari",
    "mild headache",
    "pilek dan bersin-bersin",
    "sakit perut ringan setelah makan",
    "sore throat and runny nose",
    "demam 38 derajat sejak kemarin",
    # Explicit negations
    "tidak ada nyeri dada",
    "no chest pain, mild cough",
    "denies chest pain",
    "batuk tanpa sesak napas berat",
    # Look-alikes that are not emergencies
    "tidak bisa bernapas lewat hidung karena pilek",
    "can't breathe through my nose",
    "keracunan makanan ringan, mual",
    "mild food poisoning",
])
def test_no_red_flags(text):
    assert find_red_flags(text) == []


def test_negation_does_not_cross_clauses():
    # "no fever" must not cancel the chest pain in the next clause.
    assert find_red_flags("no fever, chest pain since morning") == [
        "chest pain / nyeri dada"
    ]


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["", "   ", "ab", "123 456", "!!!"])
def test_input_error_rejects_unusable_text(text):
    assert input_error(text) is not None


@pytest.mark.parametrize("text", ["pusing", "batuk ringan", "chest pain"])
def test_input_error_accepts_real_text(text):
    assert input_error(text) is None


# --------------------------------------------------------------------------
# Decision rules
# --------------------------------------------------------------------------

def test_confident_model_prediction_is_kept():
    a = assess("batuk ringan sudah dua hari", probs(low=0.98, medium=0.01, high=0.01))
    assert a.risk == LOW
    assert a.model_label == LOW
    assert not a.escalated
    assert not a.needs_review


def test_red_flag_escalates_confident_medium_prediction():
    # Real model output for this text: MEDIUM_RISK at 100%.
    a = assess("chest pain and shortness of breath", probs(medium=1.0))
    assert a.model_label == MEDIUM
    assert a.risk == HIGH
    assert a.escalated
    assert not a.needs_review  # escalation never blocks dispatch


def test_high_probability_alert_escalates():
    a = assess(
        "nyeri perut kanan bawah dan demam",
        probs(medium=0.80, high=HIGH_ALERT_THRESHOLD, low=0.05),
    )
    assert a.risk == HIGH
    assert any("probability" in r for r in a.escalation_reasons)


def test_small_high_probability_does_not_escalate():
    a = assess(
        "nyeri perut kanan bawah dan demam",
        probs(medium=0.90, high=HIGH_ALERT_THRESHOLD - 0.01, low=0.01 + 0.0),
    )
    assert a.risk == MEDIUM
    assert not a.escalated


def test_low_confidence_requires_review():
    a = assess("mild headache", probs(low=0.68, medium=0.29, high=0.03))
    assert a.risk == LOW
    assert a.model_confidence < CONFIDENCE_THRESHOLD
    assert a.needs_review


def test_low_confidence_is_not_reviewed_when_escalated():
    a = assess("chest pain", probs(medium=0.5, low=0.45, high=0.05))
    assert a.risk == HIGH
    assert not a.needs_review


def test_truncated_input_requires_review():
    a = assess("batuk ringan sudah dua hari", probs(low=0.99, medium=0.01), was_truncated=True)
    assert a.needs_review


@pytest.mark.parametrize("text", ["banana", "asdfghjkl"])
def test_one_word_non_medical_input_requires_review(text):
    # The real model labels these LOW_RISK with ~100% confidence.
    a = assess(text, probs(low=1.0))
    assert a.needs_review


def test_one_word_red_flag_does_not_require_review():
    a = assess("kejang", probs(medium=0.9, low=0.1))
    assert a.risk == HIGH
    assert not a.needs_review


def test_missing_label_raises():
    with pytest.raises(ValueError):
        assess("batuk", {HIGH: 0.5, LOW: 0.5})
