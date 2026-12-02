"""Safety layer that sits between the NLP model and the dispatch decision.

The model alone can be confidently wrong: it labels classic heart-attack
descriptions as MEDIUM_RISK with 90-100% confidence and gibberish as LOW_RISK
with 100% confidence. Under-triage (sending a critical patient to a lower level
of care) is far more dangerous than over-triage, so the rules here are
deliberately asymmetric:

* RED symptoms (Indonesian + English) always escalate to HIGH_RISK.
* A non-trivial model probability for HIGH_RISK escalates to HIGH_RISK.
* CAUTION symptoms, low confidence, truncated or very short input, or an
  unavailable model require a clinician to confirm the risk level.

Policy: a final HIGH_RISK never blocks dispatch. A review can only lead to a
downgrade, so blocking a HIGH case would only delay care. Review applies only
when the final risk is below HIGH (or not set at all).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

HIGH = "HIGH_RISK"
MEDIUM = "MEDIUM_RISK"
LOW = "LOW_RISK"

# Ordered from most to least severe.
RISK_LEVELS = [HIGH, MEDIUM, LOW]
SEVERITY = {LOW: 0, MEDIUM: 1, HIGH: 2}

# Predictions below this confidence are held for clinician review.
CONFIDENCE_THRESHOLD = 0.70

# If the model gives HIGH_RISK at least this probability, escalate to HIGH
# even when another label wins the argmax. This default suits the original
# model; a retrained model carries its own tuned value (triage/model_settings.py).
HIGH_ALERT_THRESHOLD = 0.15

# Descriptions shorter than this (in words) need clinician review unless a
# RED symptom was found. Catches inputs such as "banana" or "asdfghjkl", which
# the model labels LOW_RISK with ~100% confidence.
MIN_WORDS = 2

# Shortest description accepted at all.
MIN_CHARS = 3


# --------------------------------------------------------------------------
# Symptom patterns
# --------------------------------------------------------------------------

_NAPAS = r"(?:berna[pf]as|na[pf]as)"            # (ber)napas / (ber)nafas
_NOT_ID = r"(?:tidak|tak|gak|ga|nggak|enggak|ngga|gk)"
_SIDE_ID = r"(?:kiri|kanan)"
_SUDDEN_ID = r"(?:tiba-tiba|tiba2|mendadak)"
_WEAK_ID = r"(?:lemas|lemes|lemah|lumpuh|kebas|mati\s+rasa)"
_LIMB_ID = r"(?:tangan|kaki|lengan)"
_PRONOUN_EN = r"(?:my\s+|his\s+|her\s+|their\s+|the\s+)?"
_NOSE_EN = rf"(?!\s+(?:through|from|via)\s+{_PRONOUN_EN}nose)"
_NOSE_ID = r"(?!\s+(?:lewat|melalui|dari|pakai)\s+hidung)"
# Words allowed between "dada" and how it feels: "dada kiri saya rasanya seperti ditindih".
_CHEST_SIDE_ID = r"(?:kiri|kanan|sebelah\s+(?:kiri|kanan)|bagian\s+(?:tengah|depan|kiri|kanan))"
_CHEST_FILLER_ID = (
    r"(?:terasa|rasanya|rasa|seperti|kayak|kaya|bagai|bagaikan|sedang|lagi|sangat|sekali|"
    r"amat|tiba-tiba|mendadak|jadi|makin|semakin|mulai|ada|yang)"
)
# Words allowed between "throat"/"tenggorokan" and how it feels.
_THROAT_FILLER_ID = (
    r"(?:saya|aku|dia|beliau|terasa|rasanya|rasa|seperti|kayak|kaya|mulai|jadi|"
    r"makin|semakin|sudah|udah|tiba-tiba|langsung)"
)
_THROAT_FILLER_EN = (
    r"(?:is|are|was|were|feels?|felt|seems?|keeps?|kept|getting|got|started|starting|"
    r"has|had|been|becoming|became|to|so|very|really|like|it|it'?s|all)"
)
_MANY = r"[1-9]\d+"                             # 10 or more

# RED: escalate to HIGH_RISK.
RED_FLAG_PATTERNS: dict[str, list[str]] = {
    "chest pain / nyeri dada": [
        r"\b(?:nyeri|sakit|ngilu|perih)\s+(?:di\s+|pada\s+|bagian\s+)?dada\b",
        # "dada saya sakit", "dadaku rasanya seperti ditindih benda berat": an
        # owner and a few filler words may sit between "dada" and the feeling.
        rf"\bdada(?:ku|nya)?\s+(?:{_CHEST_SIDE_ID}\s+)?(?:saya\s+|aku\s+|dia\s+|beliau\s+)?"
        rf"(?:{_CHEST_SIDE_ID}\s+)?(?:{_CHEST_FILLER_ID}\s+){{0,3}}"
        r"(?:nyeri|sakit|berat|tertekan|tertindih|ditindih|ditimpa|dihimpit|terhimpit|diremas|"
        r"ditekan|ditusuk|diikat|terikat)",
        r"\b(?:benda|beban|batu|barang)\s+berat\s+(?:yang\s+)?"
        r"(?:menekan|menindih|menimpa|menghimpit|di\s+atas)\s+dada",
        r"\bchest\s+(?:pain|tightness|pressure|discomfort)",
        # "my chest feels tight", "chest has felt like something heavy is
        # pressing on it", "an elephant sitting on my chest"
        r"\bchest\s+(?:has\s+|had\s+|is\s+|was\s+)?(?:been\s+)?(?:feels?|felt|feeling|getting|gets)\s+"
        r"(?:so\s+|very\s+|really\s+|a\s+bit\s+|kind\s+of\s+)?"
        r"(?:tight|heavy|squeezed|crushed|pressed|constricted)\b",
        r"\bchest\b[^.;!?\n]{0,40}?\b(?:something|someone|somebody|a\s+(?:heavy\s+)?weight|"
        r"an?\s+(?:elephant|brick|rock|stone|band|vice))\s+(?:heavy\s+)?(?:is\s+|was\s+)?"
        r"(?:pressing|sitting|squeezing|crushing|lying|standing|tightening)\b",
        r"\b(?:something|someone|somebody|a\s+(?:heavy\s+)?weight|an?\s+(?:elephant|brick|rock|stone))"
        r"\s+(?:heavy\s+)?(?:is\s+|was\s+)?(?:pressing|sitting|lying|standing)\s+on\s+"
        r"(?:my|his|her|their|the)\s+chest\b",
        r"\b(?:tight|heavy|crushing|squeezing|pressing)\s+(?:feeling|sensation)\s+(?:in|on|across)\s+"
        r"(?:the\s+|my\s+|his\s+|her\s+)?chest\b",
        r"\bpain\s+in\s+(?:the\s+|my\s+|his\s+|her\s+)?chest\b",
        # "pain in the front of the chest", "discomfort on the left side of
        # my chest"; chest WALL pain stays out, as "nyeri dinding dada" does.
        r"\b(?:pain|discomfort|pressure|tightness|heaviness)\s+(?:in|on|across|all\s+over)\s+"
        r"(?:the\s+|my\s+|his\s+|her\s+)?(?:(?:front|middle|centre|center|left\s+side|"
        r"right\s+side)\s+of\s+(?:the\s+|my\s+|his\s+|her\s+)?|left\s+|right\s+)?"
        r"chest\b(?!\s+wall)",
        rf"\bdada(?:nya)?\s+(?:bagian\s+depan\s+|kiri\s+|kanan\s+)?(?:terasa\s+|rasanya\s+)?"
        rf"{_NOT_ID}\s+(?:nyaman|enak)\b",
        rf"\b(?:rasa\s+)?{_NOT_ID}\s+(?:nyaman|enak)\s+(?:di|pada)\s+(?:bagian\s+)?dada\b",
        r"\bangina\b",
        r"\bserangan\s+jantung\b",
        r"\bheart\s+attack\b",
    ],
    "cardiac arrest / henti jantung": [
        r"\bhenti\s+jantung\b",
        r"\bjantung(?:nya)?\s+(?:berhenti|tidak\s+berdetak|ga\s+berdetak|gak\s+berdetak)",
        rf"\b{_NOT_ID}\s+ada\s+(?:denyut\s+)?nadi\b",
        r"\b(?:denyut\s+)?nadi(?:nya)?\s+(?:tidak|tak|gak|ga|nggak)\s+(?:teraba|ada|berdenyut)",
        r"\bcardiac\s+arrest\b",
        r"\bno\s+pulse\b",
        r"\bpulseless\b",
        r"\bheart\s+(?:has\s+|had\s+)?stopped\b",
    ],
    "not breathing / gagal napas": [
        rf"\b{_NOT_ID}\s+(?:lagi\s+)?(?:bisa\s+|dapat\s+)?(?:tarik\s+)?{_NAPAS}\b{_NOSE_ID}",
        rf"\b{_NOT_ID}\s+ada\s+(?:tanda\s+)?{_NAPAS}",
        rf"\b{_NAPAS}(?:nya)?\s+{_NOT_ID}\s+ada\b",
        rf"\b(?:henti|gagal)\s+{_NAPAS}",
        rf"\bberhenti\s+{_NAPAS}",
        r"\bno\s+longer\s+breathing\b",
        rf"\b{_NAPAS}(?:nya)?\s+(?:berhenti|terhenti|satu-satu|satu\s+satu|tersengal)",
        r"\bmegap[-\s]?megap\b",
        r"\btersengal-sengal\b",
        rf"\bsesak\s+(?:{_NAPAS}\s+)?(?:sekali|banget|bgt|berat|hebat|parah)\b",
        r"\b(?:saturasi|kadar)\s+oksigen(?:nya)?\s+(?:darah\s+)?(?:rendah|turun|menurun|drop)\b",
        r"\bdesaturasi\b",
        r"\blow\s+(?:blood\s+)?(?:oxygen|o2)(?:\s+(?:level|saturation|sats?))?\b",
        r"\b(?:oxygen|o2)\s+(?:level|saturation|sats?)\s+(?:is\s+)?(?:low|dropping|falling)\b",
        r"\bdesaturat",
        rf"\b(?:sampai|sampe)\s+{_NOT_ID}\s+bisa\s+(?:bicara|ngomong)\b",
        r"\b(?:bibir|wajah|muka|kulit)(?:nya)?\s+(?:membiru|biru|kebiruan)\b",
        rf"\b(?:not|no|stopped|isn'?t|can'?t|cannot|can\s+not|unable\s+to)\s+"
        rf"breath(?:e|ing)?\b{_NOSE_EN}",
        r"\bgasping\b",
        # "I can hardly breathe" says the same as "hampir tidak bisa bernapas".
        r"\b(?:hardly|barely|scarcely)\s+(?:able\s+to\s+)?(?:breathe|breathing|"
        rf"catch\s+(?:my|his|her|their|a)\s+breath)\b{_NOSE_EN}",
        r"\bsevere\s+(?:shortness\s+of\s+breath|difficulty\s+breathing|breathlessness)",
        r"\b(?:can'?t|cannot|unable\s+to)\s+speak\s+in\s+full\s+sentences\b",
        r"\b(?:blue|bluish)\s+lips\b",
        r"\bturning\s+blue\b",
    ],
    "unconscious / tidak sadar": [
        rf"\b{_NOT_ID}\s+sadar(?:kan\s+diri)?\b",
        rf"\b{_NOT_ID}\s+(?:responsif|merespons?|respon)\b",
        rf"\b{_NOT_ID}\s+(?:bisa\s+)?dibangunkan\b",
        rf"\b{_NOT_ID}\s+bangun(?:-bangun|2)\b",
        r"\b(?:won'?t|will\s+not|doesn'?t|does\s+not|can'?t|cannot)\s+wake\s+"
        r"(?:up|him|her|them)\b",
        r"\bhilang\s+kesadaran\b",
        r"\bpingsan\b",
        r"\bkolaps\b",
        r"\bunconscious\b",
        r"\bunresponsive\b",
        r"\bnon-?responsive\b",
        r"\bnot\s+(?:responsive|responding)\b",
        r"\bcollapsed\b",
        r"\bpassed\s+out\b",
        r"\b(?:lost|loss\s+of)\s+consciousness\b",
        r"\bfaint(?:ed|ing)\b",
    ],
    # Found by the evaluation: KTAS experts rated "altered mental state" HIGH
    # in 25 of 26 development cases, and the rules did not recognise it.
    "altered consciousness / penurunan kesadaran": [
        r"\b(?:perubahan|penurunan|gangguan)\s+kesadaran\b",
        r"\bkesadaran(?:nya)?\s+(?:menurun|turun|berkurang|terganggu|berubah)\b",
        r"\b(?:linglung|bingung)\s+mendadak\b",
        rf"\b{_SUDDEN_ID}\s+(?:linglung|bingung)\b",
        r"\b(?:susah|sulit|sukar)\s+(?:di)?bangun(?:kan|in)\b",
        r"\bdelirium\b",
        r"\baltered\s+(?:mental\s+(?:state|status)|consciousness|mentation|"
        r"level\s+of\s+consciousness)\b",
        r"\b(?:decreased|reduced|declining|lowered|impaired|depressed)\s+"
        r"(?:level\s+of\s+)?consciousness\b",
        r"\b(?:less|not)\s+alert\b",
        r"\b(?:hard|difficult)\s+to\s+(?:wake|rouse)\b",
        r"\b(?:sudden(?:ly)?|acute(?:ly)?)\s+confus",
    ],
    # Individual stroke signs (face, speech, limb) are judged by
    # _stroke_level() because they need onset context. An explicit mention of
    # a stroke is RED unless it is clearly a past one ("riwayat stroke").
    "stroke signs / tanda stroke": [
        r"(?<!riwayat\s)(?<!pernah\s)(?<!pasca\s)(?<!history\sof\s)(?<!risk\sof\s)"
        r"(?<!post-)(?<!post\s)\bstroke\b",
        r"\bheatstroke\b",
    ],
    "choking / tersedak": [
        rf"\b(?:tersedak|keselek)\b[^.;!?\n]*?\b{_NOT_ID}\s+bisa\s+"
        rf"(?:bicara|berbicara|ngomong|batuk|bersuara|{_NAPAS})",
        rf"\b{_NOT_ID}\s+bisa\s+(?:bicara|berbicara|ngomong|batuk|bersuara|{_NAPAS})"
        r"[^.;!?\n]*?\b(?:tersedak|keselek)\b",
        r"\bchok(?:ing|ed)\b[^.;!?\n]*?\b(?:can'?t|cannot|unable\s+to|not)\s+"
        r"(?:breathe|breathing|speak|speaking|talk|talking|cough|coughing)\b",
        r"\b(?:can'?t|cannot|unable\s+to)\s+(?:breathe|speak|talk|cough)\b"
        r"[^.;!?\n]*?\bchok(?:ing|ed)\b",
    ],
    "sudden severe headache / sakit kepala hebat mendadak": [
        rf"\bsakit\s+kepala\s+(?:hebat|parah|luar\s+biasa|terhebat)\s+(?:dan\s+)?{_SUDDEN_ID}",
        rf"\b{_SUDDEN_ID}\s+sakit\s+kepala\s+(?:sangat\s+)?(?:hebat|parah|luar\s+biasa)",
        r"\bworst\s+headache\s+(?:of\s+(?:my|his|her|their)\s+life|ever)\b",
        r"\bthunderclap\s+headache\b",
        r"\bsudden\s+(?:severe|excruciating)\s+headache\b",
    ],
    "severe bleeding / perdarahan hebat": [
        r"\bpe[nr]darahan\s+(?:hebat|banyak|deras|deres|parah|"
        rf"{_NOT_ID}\s+(?:mau\s+)?berhenti)",
        r"\bdarah(?:nya)?\s+(?:keluar|mengalir|ngucur|mengucur|muncrat)\s+(?:terus\s+)?"
        rf"(?:deras|deres|banyak|terus|{_NOT_ID}\s+(?:mau\s+)?berhenti)",
        rf"\bdarah(?:nya)?\s+(?:mengucur|muncrat|{_NOT_ID}\s+(?:mau\s+)?berhenti)",
        rf"\bkeluar\s+darah\s+(?:yang\s+)?(?:sangat\s+|cukup\s+)?(?:banyak|deras|deres|"
        rf"terus(?:-menerus)?|{_NOT_ID}\s+(?:mau\s+)?berhenti)",
        r"\bberdarah\s+(?:banyak|hebat|deras|deres|terus(?:-menerus)?)\b",
        r"\bmuntah\s+darah\b",
        r"\b(?:severe|heavy|massive|uncontrolled|uncontrollable|profuse)\s+bleeding\b",
        r"\bbleeding\s+(?:a\s+lot|badly|heavily|profusely|(?:that\s+)?won'?t\s+stop|"
        r"does\s*n[o']t\s+stop)",
        r"\b(?:lots?\s+of|losing\s+a\s+lot\s+of)\s+blood\b",
        r"\bblood\s+(?:is\s+)?(?:gushing|spurting|pouring)\b",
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
        # A swollen, tight or closing throat or tongue: the airway may close.
        rf"\b(?:tenggorokan|kerongkongan|lidah)(?:ku|nya)?\s+(?:{_THROAT_FILLER_ID}\s+)*"
        r"(?:bengkak|membengkak|tercekik|tercekat|tertutup|menutup|menyempit|sempit|"
        r"mengecil|sesak|tebal|menebal)\b",
        rf"\b(?:throat|airway)\s+(?:{_THROAT_FILLER_EN}\s+)*"
        r"(?:tight\w*|clos(?:e|es|ed|ing)|constrict\w*|narrow\w*|swell\w*|swollen)\b",
        rf"\btongue\s+(?:{_THROAT_FILLER_EN}\s+)*(?:swell\w*|swollen|thick\w*)\b",
        r"\b(?:tightness|tightening|closing|swelling|constriction)\s+(?:in|of)\s+"
        r"(?:the\s+|my\s+|his\s+|her\s+|their\s+)?throat\b",
        r"\btight\s+throat\b",
        r"\bswollen\s+(?:throat|tongue)\b",
    ],
    "poisoning / overdosis": [
        r"\boverdosis\b",
        r"\boverdose",
        r"\bkeracunan\b(?!\s+makanan)",
        r"(?<!food\s)\bpoison(?:ed|ing)\b",
        r"\bbotulism",
        r"\b(?:minum|menelan|nelen|telan|tertelan)\s+(?:racun|baygon|pestisida|"
        r"insektisida|pembersih|cairan\s+pembersih|bayclin|pemutih|minyak\s+tanah|bensin)",
        r"\b(?:drank|swallowed|ingested)\s+(?:some\s+)?(?:bleach|poison|pesticide|"
        r"insecticide|antifreeze|drain\s+cleaner|kerosene)",
        # Pill-count ingestion: 10+ tablets, a handful or a whole bottle.
        r"\b(?:minum|menelan|nelen|nelan|telan|makan)\s+(?:\w+\s+){0,3}?"
        rf"(?:{_MANY}\s*(?:tablet|pil|butir|kapsul|strip)|segenggam|sebotol|satu\s+botol|"
        r"semua\s+obat)",
        r"\b(?:obat|pil|tablet)\s+segenggam\b",
        r"\bsegenggam\s+(?:obat|pil|tablet)\b",
        r"\b(?:took|swallowed|ate|taken|had|overdosed\s+on)\s+(?:\w+\s+){0,3}?"
        rf"(?:{_MANY}\s+(?:\w+\s+)?(?:pills?|tablets?|capsules?)|a\s+handful\s+of|"
        r"(?:a|the)\s+(?:whole\s+)?bottle\s+of)",
    ],
    "self-harm / bunuh diri": [
        r"\bbunuh\s+diri\b",
        r"\bmengakhiri\s+hidup",
        r"\bgantung\s+diri\b",
        r"\b(?:loncat|lompat|melompat|terjun)\s+dari\s+(?:atas\s+)?(?:jembatan|gedung|atap|"
        r"lantai|apartemen|tower|menara)",
        r"\b(?:potong|iris|sayat|menyayat|memotong)\s+(?:urat\s+)?nadi",
        r"\bsuicid",
        r"\bself[-\s]harm",
        r"\bkill\s+(?:myself|himself|herself|themselves)\b",
        r"\bend\s+(?:my|his|her|their)\s+(?:own\s+)?life\b",
        r"\bjump(?:ing)?\s+off\b",
        r"\b(?:cut|slit|slash)\s+(?:my|his|her|their)\s+wrists?\b",
        r"\bhang\s+(?:myself|himself|herself|themselves)\b",
    ],
    "penetrating trauma / luka tembus": [
        r"\bluka\s+(?:tembak|tusuk|bacok)\b",
        r"\b(?:gunshot|stab)\s+wound",
        r"\btertembak\b",
    ],
}

# CAUTION: clinician review required unless the final risk is already HIGH.
CAUTION_PATTERNS: dict[str, list[str]] = {
    "breathing difficulty / sesak napas": [
        rf"\b(?:susah|sulit|sukar)\s+{_NAPAS}",
        r"\bsesak\b",
        r"\b(?:shortness|short)\s+of\s+breath\b",
        r"\b(?:difficulty|trouble|struggling)\s+(?:breathing|to\s+breathe)\b",
        r"\b(?:hard|difficult)\s+to\s+breathe\b",
        r"\bbreathless",
        r"\bwheez",
        r"\bmengi\b",
    ],
    "possible poisoning / dugaan keracunan": [
        r"\bkeracunan\s+makanan\b",
        r"\bfood\s+poisoning\b",
        r"\bjamur\s+(?:liar|beracun|hutan)\b",
        r"\b(?:wild|poisonous|toxic)\s+mushrooms?\b",
    ],
    "choking episode / tersedak": [
        r"\b(?:tersedak|keselek)\b",
        r"\bchok(?:ing|ed)\b",
    ],
    "confusion / linglung": [
        r"\blinglung\b",
        r"\b(?:kesadaran|keadaan)\s+bingung\b",
        r"\bconfus(?:ed|ion)\b",
        r"\bdisorient",
    ],
    "passive suicidal thoughts / ingin mati": [
        r"\b(?:ingin|pengin|pengen|pingin|kepingin|mau)\s+mati\b(?!\s+rasa)",
        r"\bwant(?:s|ed)?\s+to\s+die\b",
        r"\bwish(?:es)?\s+(?:i|he|she|they)\s+(?:was|were)\s+dead\b",
        r"\bbetter\s+off\s+dead\b",
    ],
}


def _compile(groups: dict[str, list[str]]) -> dict[str, list[re.Pattern]]:
    return {
        name: [re.compile(p, re.IGNORECASE) for p in patterns]
        for name, patterns in groups.items()
    }


_COMPILED_RED = _compile(RED_FLAG_PATTERNS)
_COMPILED_CAUTION = _compile(CAUTION_PATTERNS)

# A match is ignored only when a negation cue DIRECTLY precedes it, optionally
# with a few neutral filler words in between:
#   "tidak nyeri dada", "tidak ada keluhan nyeri dada", "no history of stroke",
#   "does not have chest pain", "tidak pernah pingsan"
# Any other word in between ends the negation, so "without warning not
# breathing" and "tidak ada keluhan lalu tidak bernapas" still match.
# RED phrases that themselves start with a negation word ("tidak bernapas",
# "not breathing", "tidak sadar") are safe: the match starts AT the cue, so
# nothing negating precedes it.
_NEGATION_CUE = (
    rf"(?:{_NOT_ID}(?:\s+ada)?|tdk|tanpa|bukan|"
    r"no|not|never|denies|denied|without|negative\s+for)"
)
_NEGATION_FILLER = (
    r"(?:any|signs?\s+of|history\s+of|have|has|had|experienced?|"
    r"keluhan|gejala|tanda(?:-tanda)?|riwayat|adanya|lagi|pernah|"
    r"mengalami|merasa|merasakan)"
)
_NEGATED_PREFIX = re.compile(
    rf"\b{_NEGATION_CUE}\s+(?:{_NEGATION_FILLER}\s+)*$", re.IGNORECASE
)


def _is_negated(text: str, match_start: int) -> bool:
    return bool(_NEGATED_PREFIX.search(text[:match_start]))


def _mentions(text: str, patterns: list[re.Pattern]) -> bool:
    return any(
        not _is_negated(text, m.start())
        for pattern in patterns
        for m in pattern.finditer(text)
    )


def _find(text: str, compiled: dict[str, list[re.Pattern]]) -> list[str]:
    return [name for name, patterns in compiled.items() if _mentions(text, patterns)]


# --------------------------------------------------------------------------
# Stroke signs need onset context
# --------------------------------------------------------------------------
# One stroke sign with a sudden/recent onset, or two different signs, is RED.
# Weakness of one whole side of the body is RED on its own: KTAS experts rated
# it HIGH in 7 of 9 development cases. A single face, speech or limb sign
# without onset, or any sign described as long-standing ("pelo dari kecil",
# "lemes habis olahraga"), is CAUTION: a clinician decides.

STROKE = "stroke signs / tanda stroke"
STROKE_UNCLEAR = "possible stroke sign, onset unclear / kemungkinan tanda stroke"

STROKE_SIGN_PATTERNS: dict[str, list[str]] = {
    "face": [
        rf"\b(?:wajah|muka|mulut|bibir|senyum)(?:nya)?\s+(?:{_SUDDEN_ID}\s+)?"
        r"(?:mencong|perot|merot|miring|turun\s+sebelah|tidak\s+simetris)",
        r"\b(?:face|facial)\s+droop",
        r"\b(?:face|mouth|smile)\s+(?:is\s+)?(?:drooping|lopsided|uneven)\b",
    ],
    "speech": [
        r"\b(?:bicara|ngomong|bicaranya|ngomongnya)\s+(?:jadi\s+)?(?:pelo|cadel|celat|"
        rf"tidak\s+jelas|{_NOT_ID}\s+jelas)",
        r"\bpelo\b",
        rf"\b{_NOT_ID}\s+bisa\s+(?:bicara|berbicara|ngomong)\b",
        r"\bslurred\s+speech\b",
        r"\bspeech\s+(?:is\s+)?slurred\b",
        r"\b(?:can'?t|cannot|unable\s+to)\s+(?:speak|talk)\b",
    ],
    "limb": [
        rf"\b{_LIMB_ID}\s+{_SIDE_ID}\s+(?:{_SUDDEN_ID}\s+)?{_WEAK_ID}",
        rf"\b{_SUDDEN_ID}\s+{_LIMB_ID}\s+{_SIDE_ID}\s+{_WEAK_ID}",
        rf"\b{_LIMB_ID}\s+{_SIDE_ID}\s+{_NOT_ID}\s+bisa\s+(?:di)?(?:angkat|gerak(?:kan|in)?)",
        r"\bsudden\s+(?:weakness|numbness|paralysis)",
        r"\b(?:left|right)\s+(?:arm|leg)\s+(?:is\s+|went\s+|suddenly\s+|feels\s+)*"
        r"(?:weak|numb|paralyzed|paralysed|limp)\b",
        r"\b(?:left|right)\s+(?:arm|leg|hand)\s+(?:weakness|numbness|paralysis)\b",
        rf"\b(?:can'?t|cannot|unable\s+to)\s+(?:move|lift)\s+{_PRONOUN_EN}(?:left|right)\s+"
        r"(?:arm|leg)\b",
    ],
    # Weakness of one whole side of the body (hemiparesis).
    "side": [
        rf"\b{_WEAK_ID}\s+(?:separuh|setengah|sebelah|satu\s+sisi)",
        rf"\b{_WEAK_ID}\s+(?:di\s+|pada\s+)?(?:sisi|bagian)\s+(?:badan\s+|tubuh\s+)?"
        rf"(?:sebelah\s+)?{_SIDE_ID}",
        rf"\b(?:separuh|setengah)\s+(?:badan|tubuh)(?:nya)?\s+(?:{_SIDE_ID}\s+)?"
        rf"(?:{_SUDDEN_ID}\s+)?{_WEAK_ID}",
        rf"\b(?:badan|tubuh)(?:nya)?\s+(?:sebelah|sisi)\s+{_SIDE_ID}\s+(?:{_SUDDEN_ID}\s+)?{_WEAK_ID}",
        r"\bone[-\s]sided\s+(?:weakness|numbness|paralysis)",
        r"\b(?:weakness|numbness|paralysis)\s+(?:on|of|in)\s+(?:the\s+)?(?:left|right|one)\s+"
        r"(?:side|half)\b",
        r"\b(?:left|right)[-\s]sided\s+(?:weakness|numbness|paralysis)\b",
        r"\b(?:left|right)\s+side\s+(?:of\s+(?:the\s+|my\s+|his\s+|her\s+)?body\s+)?"
        r"(?:is\s+|went\s+|suddenly\s+|feels\s+)*(?:weak|numb|paralyzed|paralysed|limp)\b",
        rf"\b(?:can'?t|cannot|unable\s+to)\s+(?:move|lift)\s+{_PRONOUN_EN}(?:left|right)\s+side\b",
        r"\bhemipare(?:sis|tic)\b",
        r"\bhemipleg",
    ],
}

_COMPILED_STROKE_SIGNS = _compile(STROKE_SIGN_PATTERNS)

_ONSET = re.compile(
    rf"\b(?:{_SUDDEN_ID}|barusan|baru\s+saja|"
    r"(?:sejak|dari)\s+(?:tadi|semalam|pagi|siang|sore|malam)|"
    r"tadi\s+(?:pagi|siang|sore|malam)|\d+\s+(?:menit|jam)\s+(?:yang\s+)?lalu|"
    r"sudden(?:ly)?|just\s+now|this\s+morning|last\s+night|"
    r"(?:\d+|an?)\s+(?:minutes?|hours?)\s+ago)\b",
    re.IGNORECASE,
)
_CHRONIC = re.compile(
    r"\b(?:(?:dari|sejak)\s+(?:kecil|lahir|dulu)|sejak\s+lama|bertahun-tahun|"
    r"sudah\s+lama|bawaan|kronis|since\s+(?:childhood|birth)|for\s+years|chronic|"
    r"lifelong)\b",
    re.IGNORECASE,
)

# Onset and chronic markers are judged per clause, so that an onset word that
# belongs to another complaint ("pelo dari kecil, tadi pagi batuk") does not
# turn a long-standing sign into an emergency.
_CLAUSE_BREAK = re.compile(
    r"[,.;:!?\n]|\b(?:dan|tapi|tetapi|namun|kemudian|terus|and|but|then)\b"
    # "lalu" = "then", except in "1 jam (yang) lalu" = "an hour ago"
    r"|(?<!jam\s)(?<!menit\s)(?<!hari\s)(?<!minggu\s)(?<!yang\s)\blalu\b",
    re.IGNORECASE,
)


def _clause_spans(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in _CLAUSE_BREAK.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def _stroke_sign_occurrences(text: str):
    for kind, patterns in _COMPILED_STROKE_SIGNS.items():
        for pattern in patterns:
            for m in pattern.finditer(text):
                if not _is_negated(text, m.start()):
                    yield kind, m.start()


def _stroke_level(text: str) -> str | None:
    """'red', 'caution' or None for face/speech/limb stroke signs.

    For each sign:
    * its clause has a chronic marker -> only an onset in the SAME clause
      makes it acute ("pelo dari kecil tapi tiba-tiba memburuk" stays
      CAUTION because "tapi" splits the clause; "pelo dari kecil, tadi pagi
      batuk" stays CAUTION);
    * otherwise an onset in the same or a neighbouring clause makes it acute
      ("Tiba-tiba, bicaranya pelo", "bicara pelo, sejak 1 jam lalu"), and
      weakness of a whole side of the body is acute even without one.
    Any acute sign, or two different non-chronic signs, is RED. Any other
    sign is CAUTION.
    """
    occurrences = list(_stroke_sign_occurrences(text))
    if not occurrences:
        return None

    spans = _clause_spans(text)
    new_kinds = set()
    for kind, pos in occurrences:
        i = next(k for k, (s, e) in enumerate(spans) if s <= pos <= e)
        clause = text[spans[i][0]:spans[i][1]]
        if _CHRONIC.search(clause):
            if _ONSET.search(clause):
                return "red"
            continue
        nearby = text[spans[max(i - 1, 0)][0]:spans[min(i + 1, len(spans) - 1)][1]]
        if kind == "side" or _ONSET.search(nearby):
            return "red"
        new_kinds.add(kind)

    if len(new_kinds) >= 2:
        return "red"
    return "caution"


# --------------------------------------------------------------------------
# Sick young infants
# --------------------------------------------------------------------------
# Found by the evaluation: "Bayi saya umur 2 bulan demam 39 derajat, lemas dan
# tidak mau menyusu" was rated MEDIUM. A fever at 3 months or younger, or an
# infant who is floppy or not feeding, needs emergency care.

SICK_INFANT = "sick young infant / bayi sakit berat"

_INFANT = re.compile(
    r"\b(?:bayi(?:nya)?|bab(?:y|ies)|infants?|newborns?|neonat\w*)\b", re.IGNORECASE
)
_YOUNG_INFANT_AGE = re.compile(
    r"\b(?:baru\s+lahir|newborn|neonat\w*|"
    r"(?:umur|usia|bayi(?:nya)?)\s+(?:\d{1,2}\s+(?:hari|minggu)|[0-3]\s+bulan)|"
    r"\d{1,2}[-\s](?:days?|weeks?)[-\s]old|[0-3][-\s]months?[-\s]old)\b",
    re.IGNORECASE,
)
_FEVER = re.compile(r"\b(?:demam|panas|fever|febrile)\b", re.IGNORECASE)
_INFANT_DANGER = re.compile(
    r"\b(?:lemas|lemes|lemah|lunglai|"
    rf"{_NOT_ID}\s+mau\s+(?:menyusu|nyusu|netek|minum|makan)|"
    r"(?:susah|sulit)\s+dibangunkan|floppy|limp|lethargic|"
    r"won'?t\s+(?:feed|eat|drink|wake)|not\s+feeding|"
    r"refus(?:es|ing)\s+(?:to\s+)?(?:feed|eat|drink))\b",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"[.;!?\n]")


def _present(pattern: re.Pattern, text: str) -> bool:
    return any(not _is_negated(text, m.start()) for m in pattern.finditer(text))


def _sick_infant(text: str) -> bool:
    """An infant who is floppy or not feeding, or one of 3 months or younger with a fever."""
    for sentence in _SENTENCE_BREAK.split(text):
        young = _YOUNG_INFANT_AGE.search(sentence)
        if not (young or _INFANT.search(sentence)):
            continue
        if _present(_INFANT_DANGER, sentence):
            return True
        if young and _present(_FEVER, sentence):
            return True
    return False


# --------------------------------------------------------------------------
# Allergic reaction with trouble breathing is anaphylaxis
# --------------------------------------------------------------------------
# Found by the evaluation: "After eating shrimp my face and lips swelled up,
# my throat feels tight and I can hardly breathe" was rated LOW by the first
# retrained model, and no rule caught it. Hives, a
# swollen face, lips or tongue, a sting or a common food allergen, together
# with any trouble breathing, meets the clinical definition of anaphylaxis.

ANAPHYLAXIS = "anaphylaxis / alergi berat"
BREATHING_DIFFICULTY = "breathing difficulty / sesak napas"

_FACE_EN = r"(?:face|lips?|tongue|mouth)"
_FACE_ID = r"(?:wajah|muka|bibir|lidah|mulut)"
_ALLERGEN_FOOD = (
    r"(?:shrimps?|prawns?|peanuts?|nuts|shellfish|seafood|crabs?|lobsters?|"
    r"udang|kacang|kepiting|kerang|cumi(?:-cumi)?|makanan\s+laut)"
)
_ALLERGIC_SIGN = re.compile(
    r"\b(?:hives|urticaria|welts|biduran|kaligata|bentol-bentol|bentol2)\b|"
    rf"\b{_FACE_EN}\s+(?:(?:and\s+\w+|is|are|was|were|got|has|have|had|been|started|"
    r"became|feels?|felt|getting|all|so|very)\s+)*(?:swollen|swelling|swell(?:ed|s)?|"
    r"puff(?:y|ed|ing))\b|"
    rf"\b(?:swollen|puffy)\s+{_FACE_EN}\b|"
    rf"\bswelling\s+(?:of|in|on|around)\s+(?:the\s+|my\s+|his\s+|her\s+|their\s+)?{_FACE_EN}\b|"
    rf"\b{_FACE_ID}(?:ku|nya)?\s+(?:(?:dan\s+\w+|saya|aku|dia|beliau|terasa|jadi|mulai|"
    r"sudah|udah|tiba-tiba|langsung)\s+)*(?:bengkak|membengkak)\b|"
    rf"\bbengkak\s+(?:di\s+|pada\s+)?{_FACE_ID}\b|"
    r"\b(?:allergic\s+reaction|reaksi\s+alergi)\b|"
    r"\b(?:bee|wasp|hornet)\s+stings?\b|\bstung\s+by\b|"
    r"\b(?:disengat|tersengat|sengatan)\s+(?:\w+\s+)?(?:lebah|tawon|serangga)\b|"
    r"\b(?:ate|eaten|eating|had|having|makan|memakan|termakan)\s+"
    rf"(?:some\s+|a\s+|the\s+)?(?:\w+\s+)?{_ALLERGEN_FOOD}\b",
    re.IGNORECASE,
)


def _allergic_breathing(text: str) -> bool:
    """Signs of an allergic reaction together with trouble breathing."""
    return _present(_ALLERGIC_SIGN, text) and _mentions(
        text, _COMPILED_CAUTION[BREATHING_DIFFICULTY]
    )


def find_red_flags(text: str) -> list[str]:
    """Names of RED symptom groups mentioned (and not negated) in `text`."""
    found = _find(text, _COMPILED_RED)
    if STROKE not in found and _stroke_level(text) == "red":
        found.append(STROKE)
    if _sick_infant(text):
        found.append(SICK_INFANT)
    if ANAPHYLAXIS not in found and _allergic_breathing(text):
        found.append(ANAPHYLAXIS)
    return found


def find_caution_flags(text: str) -> list[str]:
    """Names of CAUTION symptom groups mentioned (and not negated) in `text`."""
    found = _find(text, _COMPILED_CAUTION)
    if _stroke_level(text) == "caution" and STROKE not in _find(text, _COMPILED_RED):
        found.append(STROKE_UNCLEAR)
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
    """Model output (if any) plus the safety layer's decision.

    `risk` is None when no model prediction is available and no RED symptom
    was found: a clinician must then choose the risk level.
    """

    risk: str | None
    model_label: str | None = None
    model_confidence: float | None = None
    probabilities: dict[str, float] | None = None
    red_flags: list[str] = field(default_factory=list)
    caution_flags: list[str] = field(default_factory=list)
    escalation_reasons: list[str] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    was_truncated: bool = False

    @property
    def model_available(self) -> bool:
        return self.probabilities is not None

    @property
    def escalated(self) -> bool:
        return bool(self.escalation_reasons)

    @property
    def needs_review(self) -> bool:
        return bool(self.review_reasons)


def assess(
    text: str,
    probabilities: dict[str, float] | None,
    was_truncated: bool = False,
    high_alert_threshold: float = HIGH_ALERT_THRESHOLD,
) -> Assessment:
    """Apply the safety rules to the model's class probabilities.

    Pass `probabilities=None` when the model is unavailable: RED symptoms still
    escalate to HIGH, otherwise the case is left for manual triage. Pass the
    model's own `high_alert_threshold` (TriageModel.high_alert_threshold).
    """
    red_flags = find_red_flags(text)
    caution_flags = find_caution_flags(text)
    escalation_reasons = []
    review_reasons = []

    if probabilities is None:
        model_label = model_confidence = None
        risk = None
    else:
        missing = set(RISK_LEVELS) - set(probabilities)
        if missing:
            raise ValueError(
                f"Model probabilities are missing labels: {sorted(missing)}"
            )
        model_label = max(probabilities, key=probabilities.get)
        model_confidence = probabilities[model_label]
        risk = model_label

    if risk != HIGH and red_flags:
        risk = HIGH
        escalation_reasons.append(
            "red-flag symptoms mentioned: " + ", ".join(red_flags)
        )

    if (
        risk != HIGH
        and probabilities is not None
        and probabilities[HIGH] >= high_alert_threshold
    ):
        risk = HIGH
        escalation_reasons.append(
            f"model gives HIGH_RISK a {probabilities[HIGH]:.0%} probability "
            f"(alert threshold {high_alert_threshold:.0%})"
        )

    # Review only matters when the final risk is below HIGH.
    if risk != HIGH:
        if probabilities is None:
            review_reasons.append(
                "the AI model is unavailable, so a clinician must set the "
                "risk level (manual triage)"
            )
        elif model_confidence < CONFIDENCE_THRESHOLD:
            review_reasons.append(
                f"model confidence {model_confidence:.0%} is below "
                f"{CONFIDENCE_THRESHOLD:.0%}"
            )

        if caution_flags:
            review_reasons.append(
                "warning signs mentioned: " + ", ".join(caution_flags)
            )

        if was_truncated:
            review_reasons.append(
                "the description was too long and only its first part was "
                "assessed"
            )

        if probabilities is not None and word_count(text) < MIN_WORDS:
            review_reasons.append(
                "the description is very short; the model is unreliable on "
                "one-word or non-medical input"
            )

    return Assessment(
        risk=risk,
        model_label=model_label,
        model_confidence=model_confidence,
        probabilities=dict(probabilities) if probabilities is not None else None,
        red_flags=red_flags,
        caution_flags=caution_flags,
        escalation_reasons=escalation_reasons,
        review_reasons=review_reasons,
        was_truncated=was_truncated,
    )
