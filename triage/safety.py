"""Safety layer that sits between the NLP model and the dispatch decision.

The model alone can be confidently wrong: it labels classic heart-attack
descriptions as MEDIUM_RISK with 90-100% confidence and gibberish as LOW_RISK
with 100% confidence. Under-triage (sending a critical patient to a lower level
of care) is far more dangerous than over-triage, so the rules here are
deliberately asymmetric:

* Red-flag symptoms (Indonesian + English) always escalate to HIGH_RISK.
* A non-trivial model probability for HIGH_RISK escalates to HIGH_RISK.
* Low confidence, truncated input or a very short description requires a
  clinician to confirm the risk level before dispatch.

Escalations never block dispatch (erring towards more care is acceptable);
review reasons do.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

HIGH = "HIGH_RISK"
MEDIUM = "MEDIUM_RISK"
LOW = "LOW_RISK"

# Ordered from most to least severe.
RISK_LEVELS = [HIGH, MEDIUM, LOW]

# Predictions below this confidence are held for clinician review.
CONFIDENCE_THRESHOLD = 0.70

# If the model gives HIGH_RISK at least this probability, escalate to HIGH
# even when another label wins the argmax.
HIGH_ALERT_THRESHOLD = 0.15

# Descriptions shorter than this (in words) need clinician review unless a
# red flag was found. Catches inputs such as "banana" or "asdfghjkl", which the
# model labels LOW_RISK with ~100% confidence.
MIN_WORDS = 2

# Shortest description accepted at all.
MIN_CHARS = 3


# --------------------------------------------------------------------------
# Red-flag symptoms
# --------------------------------------------------------------------------

_NAPAS = r"na[pf]as"  # napas / nafas
_BERNAPAS = r"berna[pf]as"  # bernapas / bernafas
_NOSE_EN = r"(?!\s+(?:through|from|via)\s+(?:my\s+|the\s+|his\s+|her\s+)?nose)"
_NOSE_ID = r"(?!\s+(?:lewat|melalui|dari|pakai)\s+hidung)"

RED_FLAG_PATTERNS: dict[str, list[str]] = {
    "chest pain / nyeri dada": [
        r"\b(?:nyeri|sakit|ngilu|perih)\s+(?:di\s+|pada\s+|bagian\s+)?dada\b",
        r"\bdada\s+(?:terasa\s+|seperti\s+)?(?:nyeri|sakit|berat|tertekan|tertindih|diremas|ditekan|ditusuk)",
        r"\bchest\s+(?:pain|tightness|pressure|discomfort)",
        r"\bpain\s+in\s+(?:the\s+|my\s+|his\s+|her\s+)?chest\b",
        r"\bangina\b",
        r"\bserangan\s+jantung\b",
        r"\bheart\s+attack\b",
    ],
    "not breathing / gagal napas": [
        rf"\btidak\s+(?:bisa\s+|dapat\s+)?{_BERNAPAS}{_NOSE_ID}",
        rf"\b(?:gak|ga|nggak|tak)\s+(?:bisa\s+)?{_BERNAPAS}{_NOSE_ID}",
        rf"\b(?:henti|gagal)\s+{_NAPAS}",
        rf"\bsesak\s+{_NAPAS}\s+(?:berat|hebat|parah)",
        rf"\b(?:not|no|stopped|isn'?t|can'?t|cannot|can\s+not|unable\s+to)\s+breath(?:e|ing)?\b{_NOSE_EN}",
        r"\bsevere\s+(?:shortness\s+of\s+breath|difficulty\s+breathing|breathlessness)",
        r"\bbibir\s+(?:membiru|biru)",
        r"\b(?:blue|bluish)\s+lips\b",
    ],
    "unconscious / tidak sadar": [
        r"\btidak\s+sadar(?:kan\s+diri)?\b",
        r"\b(?:hilang|penurunan)\s+kesadaran\b",
        r"\bpingsan\b",
        r"\bunconscious\b",
        r"\bunresponsive\b",
        r"\bpassed\s+out\b",
        r"\blost\s+consciousness\b",
        r"\bfaint(?:ed|ing)\b",
    ],
    "stroke signs / tanda stroke": [
        r"\b(?:wajah|muka|mulut|bibir)\s+(?:mencong|perot|merot|miring|turun\s+sebelah)",
        r"\bbicara\s+(?:pelo|cadel|tidak\s+jelas)",
        r"\bpelo\b",
        r"\b(?:lumpuh|lemah|kelemahan|mati\s+rasa|kesemutan)\s+(?:separuh|sebelah|satu\s+sisi)",
        r"\b(?:face|facial)\s+droop",
        r"\bslurred\s+speech\b",
        r"\b(?:one[-\s]sided|sudden)\s+(?:weakness|numbness|paralysis)",
        r"\bstroke\b",
    ],
    "severe bleeding / perdarahan hebat": [
        r"\bpe[nr]darahan\s+(?:hebat|banyak|deras|parah|(?:tidak|tak|ga|gak|nggak)\s+(?:mau\s+)?berhenti)",
        r"\bdarah\s+(?:mengucur|(?:tidak|tak)\s+(?:mau\s+)?berhenti)",
        r"\bmuntah\s+darah\b",
        r"\b(?:severe|heavy|massive|uncontrolled|uncontrollable|profuse)\s+bleeding\b",
        r"\bbleeding\s+(?:heavily|profusely|(?:that\s+)?won'?t\s+stop|does\s*n[o']t\s+stop)",
        r"\b(?:vomiting|throwing\s+up)\s+blood\b",
    ],
    "seizure / kejang": [
        r"\bkejang",
        r"\bseizure",
        r"\bconvuls",
    ],
    "anaphylaxis / alergi berat": [
        r"\banafilaksis\b",
        r"\banaphyla",
        r"\b(?:tenggorokan|lidah)\s+(?:bengkak|membengkak)",
        r"\b(?:throat|tongue)\s+(?:swelling|swollen|closing)",
        r"\bswollen\s+(?:throat|tongue)\b",
    ],
    "poisoning / overdosis": [
        r"\boverdosis\b",
        r"\boverdose",
        r"\bkeracunan\b(?!\s+makanan)",
        r"(?<!food\s)\bpoison(?:ed|ing)\b",
    ],
    "self-harm / bunuh diri": [
        r"\bbunuh\s+diri\b",
        r"\bsuicid",
        r"\bself[-\s]harm",
    ],
    "penetrating trauma / luka tembus": [
        r"\bluka\s+(?:tembak|tusuk|bacok)\b",
        r"\b(?:gunshot|stab)\s+wound",
        r"\btertembak\b",
    ],
}

_COMPILED_RED_FLAGS = {
    name: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    for name, patterns in RED_FLAG_PATTERNS.items()
}

# A red flag preceded (in the same clause, within two words) by an explicit
# negation such as "tidak ada nyeri dada" or "no chest pain" is ignored.
# Bare "tidak"/"not" is deliberately NOT treated as a negation: it is part of
# several red flags ("tidak bernapas", "not breathing").
_NEGATION = re.compile(
    r"\b(?:tidak\s+ada|tak\s+ada|tanpa|bukan|no|denies|denied|without|negative\s+for)"
    r"\s+(?:\S+\s+){0,2}$",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"[,.;:!?\n]")


def _is_negated(text: str, match_start: int) -> bool:
    clause = _CLAUSE_BREAK.split(text[:match_start])[-1]
    return bool(_NEGATION.search(clause))


def find_red_flags(text: str) -> list[str]:
    """Return the names of red-flag symptom groups mentioned in `text`."""
    found = []
    for name, patterns in _COMPILED_RED_FLAGS.items():
        for pattern in patterns:
            if any(not _is_negated(text, m.start()) for m in pattern.finditer(text)):
                found.append(name)
                break
    return found


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------


def word_count(text: str) -> int:
    return len(re.findall(r"[^\W\d_]+", text))


def input_error(text: str) -> str | None:
    """Return a message if the symptom text cannot be assessed at all."""
    stripped = text.strip()
    if not stripped:
        return "Please describe the patient's symptoms."
    if len(stripped) < MIN_CHARS or word_count(stripped) == 0:
        return "The symptom description is too short to assess."
    return None


# --------------------------------------------------------------------------
# Decision rules
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Assessment:
    """Model output plus the safety layer's decision."""

    model_label: str
    model_confidence: float
    probabilities: dict[str, float]
    risk: str
    red_flags: list[str] = field(default_factory=list)
    escalation_reasons: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    was_truncated: bool = False

    @property
    def escalated(self) -> bool:
        return bool(self.escalation_reasons)

    @property
    def needs_review(self) -> bool:
        return bool(self.review_reasons)


def assess(
    text: str,
    probabilities: dict[str, float],
    was_truncated: bool = False,
) -> Assessment:
    """Apply the safety rules to the model's class probabilities."""
    missing = set(RISK_LEVELS) - set(probabilities)
    if missing:
        raise ValueError(f"Model probabilities are missing labels: {sorted(missing)}")

    model_label = max(probabilities, key=probabilities.get)
    model_confidence = probabilities[model_label]
    p_high = probabilities[HIGH]

    risk = model_label
    red_flags = find_red_flags(text)
    escalation_reasons = []
    review_reasons = []

    if risk != HIGH and red_flags:
        risk = HIGH
        escalation_reasons.append(
            "red-flag symptoms mentioned: " + ", ".join(red_flags)
        )

    if risk != HIGH and p_high >= HIGH_ALERT_THRESHOLD:
        risk = HIGH
        escalation_reasons.append(
            f"model gives HIGH_RISK a {p_high:.0%} probability "
            f"(alert threshold {HIGH_ALERT_THRESHOLD:.0%})"
        )

    if not escalation_reasons and model_confidence < CONFIDENCE_THRESHOLD:
        review_reasons.append(
            f"model confidence {model_confidence:.0%} is below "
            f"{CONFIDENCE_THRESHOLD:.0%}"
        )

    if was_truncated:
        review_reasons.append(
            "the description was too long and only its first part was assessed"
        )

    if not red_flags and word_count(text) < MIN_WORDS:
        review_reasons.append(
            "the description is very short; the model is unreliable on "
            "one-word or non-medical input"
        )

    return Assessment(
        model_label=model_label,
        model_confidence=model_confidence,
        probabilities=dict(probabilities),
        risk=risk,
        red_flags=red_flags,
        escalation_reasons=escalation_reasons,
        review_reasons=review_reasons,
        was_truncated=was_truncated,
    )
