"""Load and validate the bilingual evaluation cases.

Every dataset lives in `evaluation/data/<name>/cases.csv`, one row per case,
with the same complaint in both languages:

    case_id, label, indonesian, english, ...extra columns

`label` is HIGH_RISK, MEDIUM_RISK or LOW_RISK. NOT_HIGH is used when the only
thing known is that the case is not an emergency (the mild Symptom2Disease
conditions), so any HIGH_RISK rating counts as a false alarm.

The levels mean:

- HIGH_RISK: could be life-threatening now or within the hour (ESI/KTAS 1-2)
- MEDIUM_RISK: needs emergency or urgent care within hours, stable now (ESI/KTAS 3)
- LOW_RISK: can safely wait or be seen in primary care (ESI/KTAS 4-5)

Datasets:

- ktas: 1,267 real emergency-department complaints with expert triage levels
  (Moon et al. 2019, PLOS ONE, CC BY 4.0), split into dev (for deciding what
  to change) and test (for measuring it)
- symptom2disease: 280 mild complaints that must not be rated HIGH
  (Symptom2Disease, Kaggle, CC0), split into dev and test like ktas
- vignettes: 60 hand-written cases, including everyday Indonesian; the labels
  are drafts that still need clinician review

The Indonesian text, and the readable English of the KTAS complaints, are
machine translations that have not been reviewed yet.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from triage.safety import RISK_LEVELS

DATA_DIR = Path(__file__).resolve().parent / "data"
DATASETS = ("ktas", "symptom2disease", "vignettes")
LANGUAGES = ("indonesian", "english")
NOT_HIGH = "NOT_HIGH"
LABELS = (*RISK_LEVELS, NOT_HIGH)


@dataclass(frozen=True)
class Case:
    dataset: str
    case_id: str
    label: str
    texts: dict[str, str]  # language -> complaint text
    extra: dict[str, str] = field(default_factory=dict)


def cases_path(name: str) -> Path:
    return DATA_DIR / name / "cases.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_dataset(name: str) -> list[Case]:
    """Load one dataset, raising ValueError on anything malformed."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {DATASETS}")

    cases: list[Case] = []
    seen: set[str] = set()
    for line, row in enumerate(read_csv(cases_path(name)), start=2):
        where = f"{name}/cases.csv line {line}"
        case_id = row["case_id"].strip()
        if not case_id or case_id in seen:
            raise ValueError(f"{where}: missing or duplicate case_id {case_id!r}")
        seen.add(case_id)

        label = row["label"].strip()
        if label not in LABELS:
            raise ValueError(f"{where}: unknown label {label!r}")

        texts = {lang: row[lang].strip() for lang in LANGUAGES}
        empty = [lang for lang, text in texts.items() if not text]
        if empty:
            raise ValueError(f"{where}: no {' or '.join(empty)} text")

        extra = {
            key: value
            for key, value in row.items()
            if key not in ("case_id", "label", *LANGUAGES)
        }
        cases.append(Case(name, case_id, label, texts, extra))

    kinds = {case.label == NOT_HIGH for case in cases}
    if len(kinds) > 1:
        raise ValueError(f"{name}: mixes NOT_HIGH with risk-level labels")
    return cases


def load_all(names: tuple[str, ...] | list[str] = DATASETS) -> list[Case]:
    return [case for name in names for case in load_dataset(name)]
