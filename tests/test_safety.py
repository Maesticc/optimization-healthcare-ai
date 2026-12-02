import pytest

from triage.safety import (
    ANAPHYLAXIS,
    CONFIDENCE_THRESHOLD,
    HIGH,
    HIGH_ALERT_THRESHOLD,
    LOW,
    MEDIUM,
    SICK_INFANT,
    STROKE,
    STROKE_UNCLEAR,
    assess,
    find_caution_flags,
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
    # Found missing in the Codex review
    ("patient collapsed without warning not breathing", "not breathing / gagal napas"),
    ("tidak ada keluhan lalu tidak bernapas", "not breathing / gagal napas"),
    ("sesak napas sekali", "not breathing / gagal napas"),
    ("gasping for air", "not breathing / gagal napas"),
    ("tangan kiri tiba-tiba lemas", "stroke signs / tanda stroke"),
    ("darah keluar deras", "severe bleeding / perdarahan hebat"),
    ("bleeding a lot", "severe bleeding / perdarahan hebat"),
    ("I took 30 paracetamol tablets", "poisoning / overdosis"),
    ("menelan 20 tablet parasetamol", "poisoning / overdosis"),
    ("I want to jump off a bridge", "self-harm / bunuh diri"),
    # Colloquial Indonesian suggested by Codex
    ("napasnya megap-megap, bibirnya biru", "not breathing / gagal napas"),
    ("sesak banget, kayak nggak bisa tarik napas", "not breathing / gagal napas"),
    ("tangan kiri mendadak lemes, senyumnya miring", "stroke signs / tanda stroke"),
    ("ngomongnya pelo, tangan kanan nggak bisa diangkat", "stroke signs / tanda stroke"),
    ("darah keluar deres banget dari paha", "severe bleeding / perdarahan hebat"),
    ("anak minum obat segenggam, mungkin 20 tablet", "poisoning / overdosis"),
    ("dia bilang mau loncat dari jembatan malam ini", "self-harm / bunuh diri"),
    # More variants
    ("tidak ada napas", "not breathing / gagal napas"),
    ("napasnya tidak ada", "not breathing / gagal napas"),
    ("henti jantung", "cardiac arrest / henti jantung"),
    ("nadi tidak teraba", "cardiac arrest / henti jantung"),
    ("found him with no pulse", "cardiac arrest / henti jantung"),
    ("tiba-tiba sakit kepala hebat", "sudden severe headache / sakit kepala hebat mendadak"),
    ("worst headache of my life", "sudden severe headache / sakit kepala hebat mendadak"),
    ("pasien ga sadar", "unconscious / tidak sadar"),
    ("minum baygon", "poisoning / overdosis"),
    ("left arm suddenly weak", "stroke signs / tanda stroke"),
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
    # CAUTION tier, not RED
    "bapak susah napas dari tadi",
    "habis makan jamur liar, sekarang muntah-muntah",
    "aku capek, pengin mati aja",
    "keracunan makanan setelah makan jamur liar",
    "food poisoning after home-canned food",
    # Normal doses are not an overdose
    "minum 2 tablet parasetamol",
    "took 2 tablets of ibuprofen",
    # Negated with neutral filler words
    "tidak ada keluhan nyeri dada",
    "tidak ada riwayat stroke",
    "no history of stroke",
])
def test_no_red_flags(text):
    assert find_red_flags(text) == []


@pytest.mark.parametrize("text, expected", [
    ("bapak susah napas dari tadi", "breathing difficulty / sesak napas"),
    ("chest pain and shortness of breath", "breathing difficulty / sesak napas"),
    ("habis makan jamur liar, sekarang muntah-muntah", "possible poisoning / dugaan keracunan"),
    ("keracunan makanan setelah makan jamur liar", "possible poisoning / dugaan keracunan"),
    ("food poisoning after home-canned food", "possible poisoning / dugaan keracunan"),
    ("aku capek, pengin mati aja", "passive suicidal thoughts / ingin mati"),
    ("I just want to die", "passive suicidal thoughts / ingin mati"),
])
def test_caution_flags_detected(text, expected):
    assert expected in find_caution_flags(text)


def test_numbness_is_not_read_as_wanting_to_die():
    # "mati rasa" means numb. One-sided numbness is a possible stroke sign
    # (CAUTION), but it must never be read as "ingin mati".
    flags = find_caution_flags("tangan kanan mati rasa")
    assert "passive suicidal thoughts / ingin mati" not in flags
    assert STROKE_UNCLEAR in flags


@pytest.mark.parametrize("text", [
    "tidak ada sesak",
    "batuk ringan sudah dua hari",
])
def test_no_caution_flags(text):
    assert find_caution_flags(text) == []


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

@pytest.mark.parametrize("text", [
    "patient collapsed without warning not breathing",
    "tidak ada keluhan lalu tidak bernapas",
    "without fever, not breathing",
    "no pain then passed out",
])
def test_negation_only_applies_to_the_directly_following_symptom(text):
    assert find_red_flags(text), text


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


def test_each_model_can_have_its_own_alert_threshold():
    assert assess("demam tinggi", probs(medium=0.70, high=0.30)).risk == HIGH
    a = assess("demam tinggi", probs(medium=0.70, high=0.30), high_alert_threshold=0.35)
    assert a.risk == MEDIUM
    assert not a.escalated
    a = assess("demam tinggi", probs(medium=0.60, high=0.40), high_alert_threshold=0.35)
    assert a.risk == HIGH
    assert "alert threshold 35%" in a.escalation_reasons[0]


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


def test_red_flag_with_low_confidence_high_does_not_block():
    # Codex review: model already HIGH but unsure. A final HIGH never blocks.
    a = assess("chest pain", probs(high=0.40, medium=0.35, low=0.25))
    assert a.risk == HIGH
    assert not a.needs_review


def test_low_confidence_high_without_red_flag_does_not_block():
    a = assess("perut kembung dan pusing", probs(high=0.45, medium=0.30, low=0.25))
    assert a.risk == HIGH
    assert not a.needs_review


@pytest.mark.parametrize("text", [
    "bapak susah napas dari tadi",
    "habis makan jamur liar, sekarang muntah-muntah",
    "aku capek, pengin mati aja",
])
def test_caution_signs_require_review_even_when_model_is_confident(text):
    a = assess(text, probs(low=0.99, medium=0.01))
    assert a.risk == LOW
    assert a.needs_review
    assert any("warning signs" in r for r in a.review_reasons)


def test_caution_signs_do_not_block_a_high_case():
    a = assess("bapak susah napas dari tadi", probs(high=0.9, medium=0.1))
    assert a.risk == HIGH
    assert not a.needs_review


def test_model_unavailable_with_red_flag_is_high_without_review():
    a = assess("pasien tidak bernapas", None)
    assert a.risk == HIGH
    assert not a.model_available
    assert a.escalated
    assert not a.needs_review


def test_model_unavailable_without_red_flag_needs_manual_triage():
    a = assess("batuk ringan sudah dua hari", None)
    assert a.risk is None
    assert a.model_label is None
    assert a.needs_review
    assert any("manual triage" in r for r in a.review_reasons)


def test_missing_label_raises():
    with pytest.raises(ValueError):
        assess("batuk", {HIGH: 0.5, LOW: 0.5})


# --------------------------------------------------------------------------
# Second review round: bare negation, stroke onset, choking
# --------------------------------------------------------------------------

CHEST = "chest pain / nyeri dada"
NOT_BREATHING = "not breathing / gagal napas"
UNCONSCIOUS = "unconscious / tidak sadar"
CHOKING = "choking / tersedak"


@pytest.mark.parametrize("text", [
    "tidak nyeri dada",
    "tidak muntah darah",
    "tidak pingsan, cuma mual",
    "patient does not have chest pain",
    "never fainted before",
    "tidak pernah kejang",
    "tidak lagi nyeri dada",
])
def test_bare_negation_suppresses_red(text):
    assert find_red_flags(text) == []


@pytest.mark.parametrize("text", ["tidak sesak, cuma batuk", "gak sesak"])
def test_bare_negation_suppresses_caution(text):
    assert find_caution_flags(text) == []


@pytest.mark.parametrize("text, expected", [
    # Negation words that are PART of the emergency must not cancel it.
    ("tidak bernapas", NOT_BREATHING),
    ("pasien tidak lagi bernapas", NOT_BREATHING),
    ("he is no longer breathing", NOT_BREATHING),
    ("berhenti bernapas", NOT_BREATHING),
    ("patient not responding", UNCONSCIOUS),
    ("tidak bisa dibangunkan", UNCONSCIOUS),
    ("anak tidak bangun-bangun", UNCONSCIOUS),
    ("he won't wake up", UNCONSCIOUS),
    ("tidak berhenti kejang", "seizure / kejang"),
    ("tidak tahan nyeri dada", CHEST),
    ("tersedak tidak bisa ngomong", CHOKING),
    ("keselek, ga bisa napas", CHOKING),
    ("choking and can't breathe", CHOKING),
])
def test_negation_words_inside_red_phrases_still_escalate(text, expected):
    assert expected in find_red_flags(text)


@pytest.mark.parametrize("text", [
    "tangan kiri lemes habis olahraga",
    "kaki kanan kebas setelah duduk bersila",
    "bicara pelo dari kecil",
    "ayah bicaranya pelo",
])
def test_single_stroke_sign_without_onset_is_caution(text):
    assert STROKE not in find_red_flags(text)
    assert STROKE_UNCLEAR in find_caution_flags(text)


@pytest.mark.parametrize("text", [
    "ayah tiba-tiba bicara pelo",
    "bicara pelo sejak tadi pagi",
    "left arm went weak 30 minutes ago",
    "bicara pelo dari kecil, tadi pagi tiba-tiba lumpuh sebelah",
    "wajah mencong dan bicara pelo",
    "showing signs of stroke",
    "sepertinya kena stroke",
])
def test_stroke_with_onset_or_two_signs_is_red(text):
    assert STROKE in find_red_flags(text)


@pytest.mark.parametrize("text", [
    "riwayat stroke, sekarang batuk pilek",
    "post-stroke patient with a cold",
])
def test_past_stroke_is_not_red(text):
    assert find_red_flags(text) == []


def test_choking_without_airway_compromise_is_caution():
    assert find_red_flags("tersedak air minum") == []
    assert "choking episode / tersedak" in find_caution_flags("tersedak air minum")


def test_bare_sesak_is_caution_on_purpose():
    # The input field is for symptoms only. The real model labels this text
    # LOW_RISK at 100%, so dropping bare "sesak" would let it through unreviewed.
    assert "breathing difficulty / sesak napas" in find_caution_flags("bapak sesak dari tadi")


# --------------------------------------------------------------------------
# Third review round: onset must belong to the stroke sign's own clause
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    # Codex blocker: an onset word that belongs to ANOTHER complaint.
    "bicara pelo dari kecil, tadi pagi batuk",
    "kaki kanan kebas sejak kecil, 2 jam lalu makan",
    "wajah mencong dari lahir, tadi pagi demam",
    "bicara pelo dari kecil dan tadi pagi pilek",
    "pelo dari kecil, tangan kiri lemas",
    "bicara pelo dari kecil, wajah mencong dari lahir",
])
def test_chronic_sign_is_not_made_acute_by_an_unrelated_onset(text):
    assert STROKE not in find_red_flags(text)
    assert STROKE_UNCLEAR in find_caution_flags(text)


@pytest.mark.parametrize("text", [
    "Tiba-tiba, bicaranya pelo",
    "bicara pelo, sejak 1 jam lalu",
    "Sejak 1 jam lalu, tangan kiri lemas",
    "pelo dari kecil, tadi pagi tiba-tiba lumpuh sebelah",
    "tangan kiri tiba-tiba lemas dan bicara pelo",
])
def test_onset_in_the_same_or_neighbouring_clause_is_red(text):
    assert STROKE in find_red_flags(text)


@pytest.mark.parametrize("text, expected", [
    # Verified by Codex in round 3; kept as regressions.
    ("tidak ada nyeri dada, tetapi sekarang tidak bernapas", NOT_BREATHING),
    ("never had chest pain, now gasping", NOT_BREATHING),
    ("tidak pernah pingsan, sekarang pingsan", UNCONSCIOUS),
    ("tidak pernah kejang, sekarang kejang", "seizure / kejang"),
    ("tersedak, tidak bisa batuk", CHOKING),
])
def test_earlier_negation_does_not_hide_a_later_emergency(text, expected):
    assert expected in find_red_flags(text)


def test_choking_while_still_speaking_is_caution():
    text = "tersedak tapi masih bisa bicara"
    assert find_red_flags(text) == []
    assert "choking episode / tersedak" in find_caution_flags(text)


# --------------------------------------------------------------------------
# Gaps found by the bilingual evaluation (KTAS dev split and vignettes)
# --------------------------------------------------------------------------

ALTERED = "altered consciousness / penurunan kesadaran"
BLEEDING = "severe bleeding / perdarahan hebat"


@pytest.mark.parametrize("text, expected", [
    ("perubahan kesadaran", ALTERED),
    ("altered mental state", ALTERED),
    ("kesadaran menurun sejak pagi", ALTERED),
    ("drowsy and less alert", ALTERED),
    ("kakek susah dibangunkan", ALTERED),
    ("grandpa is hard to wake up", ALTERED),
    ("loss of consciousness", UNCONSCIOUS),
    ("pain in the front of the chest", CHEST),
    ("discomfort on the left side of my chest", CHEST),
    ("dada terasa tidak nyaman", CHEST),
    ("rasa tidak nyaman di dada", CHEST),
    ("hamil 7 bulan, keluar darah banyak dari jalan lahir", BLEEDING),
    ("lukanya berdarah terus", BLEEDING),
    ("kadar oksigen rendah", NOT_BREATHING),
    ("low oxygen level", NOT_BREATHING),
    ("Bayi saya umur 2 bulan demam 39 derajat", SICK_INFANT),
    ("bayi 3 minggu demam", SICK_INFANT),
    ("my 6-week-old has a fever", SICK_INFANT),
    ("bayinya lemas dan tidak mau menyusu", SICK_INFANT),
    ("the baby is floppy and won't feed", SICK_INFANT),
    ("lemah di sisi kiri tubuh", STROKE),
    ("weakness on the left side of the body", STROKE),
    ("weakness of the right half of the body", STROKE),
    ("lemah separuh badan kanan", STROKE),
])
def test_gaps_found_by_the_evaluation_are_red(text, expected):
    assert expected in find_red_flags(text)


@pytest.mark.parametrize("text", [
    "tidak ada perubahan kesadaran",
    "pain in the left chest wall",
    "nyeri dinding dada kiri",
    "bayi saya demam tapi tidak lemas dan masih mau menyusu",
    "bayi 8 bulan demam",
    "anak saya umur 3 tahun demam",
    "lukanya berdarah sedikit",
    "saya bingung mau minum obat apa",
    "feses saya sangat berdarah",
    "darah rendah sejak dulu",
])
def test_close_variants_stay_below_red(text):
    assert find_red_flags(text) == []


def test_long_standing_one_sided_weakness_is_caution():
    text = "lemah separuh badan sejak lama"
    assert STROKE not in find_red_flags(text)
    assert STROKE_UNCLEAR in find_caution_flags(text)


@pytest.mark.parametrize("text", ["kakek linglung", "she seems confused"])
def test_confusion_needs_review(text):
    assert find_red_flags(text) == []
    assert "confusion / linglung" in find_caution_flags(text)


# --------------------------------------------------------------------------
# Anaphylaxis (gap found on the vignettes: shrimp allergy rated LOW)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("my throat feels tight", ANAPHYLAXIS),
    ("it feels like my throat is closing", ANAPHYLAXIS),
    ("tightness in my throat", ANAPHYLAXIS),
    ("lips and tongue are swollen", ANAPHYLAXIS),
    ("tenggorokan terasa tercekik", ANAPHYLAXIS),
    ("tenggorokan saya terasa sempit", ANAPHYLAXIS),
    ("I can hardly breathe", NOT_BREATHING),
    ("he is barely breathing", NOT_BREATHING),
])
def test_airway_symptoms_are_red(text, expected):
    assert expected in find_red_flags(text)


@pytest.mark.parametrize("text", [
    "Habis makan udang badan saya biduran. Sekarang sesak napas.",
    "hives all over and wheezing",
    "after a bee sting she is short of breath",
    "disengat tawon lalu sesak",
    "setelah makan kacang, bibir bengkak dan mengi",
])
def test_allergic_reaction_with_trouble_breathing_is_anaphylaxis(text):
    assert ANAPHYLAXIS in find_red_flags(text)


@pytest.mark.parametrize("text", [
    "sakit tenggorokan",
    "my throat feels itchy",
    "tenggorokan terasa gatal",
    "something stuck in the throat",
    "ruam biduran",
    "swollen face",
    "allergic reaction to a medicine",
    "I can hardly breathe through my nose",
    "punya alergi debu, sering sesak kalau malam",
    "itchy rash on my arm, no swelling of my face or lips, and no trouble breathing",
    "ruam gatal di lengan, tidak ada bengkak di wajah atau bibir, dan saya tidak sesak",
])
def test_allergy_or_throat_words_alone_stay_below_red(text):
    assert find_red_flags(text) == []


# --------------------------------------------------------------------------
# Chest pain in everyday words (gap found on the vignettes: a heart attack
# described as "dada rasanya seperti ditindih benda berat" matched no rule)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "dada saya sakit",
    "dadaku sakit banget",
    "dada kiri saya seperti diremas",
    "dada saya rasanya seperti ditindih benda berat",
    "seperti ada beban berat yang menekan dada",
    "my chest feels tight",
    "my chest feels heavy",
    "it feels like an elephant is sitting on my chest",
    "my chest has felt like something heavy is pressing on it",
    "a crushing feeling in my chest",
])
def test_everyday_chest_pain_wording_is_red(text):
    assert CHEST in find_red_flags(text)


@pytest.mark.parametrize("text", [
    "dada saya tidak sakit",
    "dada kiri saya ada tahi lalat",
    "beban kerja berat membuat saya stres",
    "my chest feels fine",
    "something heavy fell on my foot",
])
def test_chest_words_without_chest_pain_stay_below_red(text):
    assert CHEST not in find_red_flags(text)
