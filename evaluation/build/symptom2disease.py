"""Rebuild `evaluation/data/symptom2disease/cases.csv`.

Source: Symptom2Disease by Niyar R Barman, Kaggle, CC0 Public Domain.
https://www.kaggle.com/datasets/niyarrbarman/symptom2disease

Only clearly mild conditions are used. None of them should be rated
HIGH_RISK, so every HIGH_RISK rating counts as a false alarm. Common Cold and
Cervical spondylosis are left out on purpose: many of their descriptions
mention chest pain, breathing problems or weak, numb limbs, which can justify
a high rating from the text alone.

For each condition, the descriptions are put in a fixed hash order. The first
PER_CONDITION form the test set; the next PER_CONDITION that do not repeat a
test description word for word form the dev set, for decisions such as tuning,
so the test set stays unseen. Each one needs an
Indonesian translation in `translations.csv`. Missing ones
are added there with an empty column and the build stops, so they can be
filled in first.

Run from the repository root:

    python -m evaluation.build.symptom2disease
"""

from __future__ import annotations

import hashlib
import sys

from evaluation.datasets import DATA_DIR, NOT_HIGH, read_csv, write_csv

S2D_DIR = DATA_DIR / "symptom2disease"
SOURCE = S2D_DIR / "source" / "Symptom2Disease.csv"
TRANSLATIONS = S2D_DIR / "translations.csv"
CASES = S2D_DIR / "cases.csv"

MILD_CONDITIONS = (
    "Acne",
    "Arthritis",
    "Dimorphic Hemorrhoids",
    "Fungal infection",
    "Impetigo",
    "Psoriasis",
    "Varicose Veins",
)
PER_CONDITION = 20  # per split
SEED = "triage-eval-v1"

# Source rows garbled by automatic paraphrasing ("it's heavy on behalf of Pine
# Tree State to run"), which cannot be translated faithfully. 542, 548 and 549
# were found when the dev split was added; excluding them leaves the test set
# as is.
EXCLUDED_ROWS = {539, 542, 543, 548, 549, 550}

TRANSLATION_COLUMNS = ["source_row", "condition", "english", "indonesian"]
CASE_COLUMNS = ["case_id", "label", "indonesian", "english", "condition", "source_row", "split"]


class MissingTranslations(Exception):
    def __init__(self, rows: list[dict]):
        super().__init__(f"{len(rows)} descriptions have no translation")
        self.rows = rows


def read_source() -> list[dict]:
    """Source rows with their 1-based position (the file's own index repeats)."""
    return [
        {"source_row": number, "condition": row["label"], "english": " ".join(row["text"].split())}
        for number, row in enumerate(read_csv(SOURCE), start=1)
    ]


def _sort_key(row: dict) -> str:
    # A hash instead of random.sample keeps the selection identical across
    # Python versions.
    return hashlib.sha256(f"{SEED}:{row['source_row']}".encode()).hexdigest()


def _normal(text: str) -> str:
    return " ".join(text.casefold().split())


def select(source: list[dict]) -> list[dict]:
    ordered = {
        condition: sorted(
            (row for row in source
             if row["condition"] == condition and row["source_row"] not in EXCLUDED_ROWS),
            key=_sort_key,
        )
        for condition in MILD_CONDITIONS
    }
    test = {condition: rows[:PER_CONDITION] for condition, rows in ordered.items()}
    test_texts = {_normal(row["english"]) for rows in test.values() for row in rows}
    selected = []
    for condition, rows in ordered.items():
        dev = [
            row for row in rows[PER_CONDITION:] if _normal(row["english"]) not in test_texts
        ][:PER_CONDITION]
        if len(test[condition]) < PER_CONDITION or len(dev) < PER_CONDITION:
            raise ValueError(f"not enough distinct rows for {condition}")
        selected += [{**row, "split": "test"} for row in test[condition]]
        selected += [{**row, "split": "dev"} for row in dev]
    return sorted(selected, key=lambda row: row["source_row"])


def read_translations() -> dict[int, dict[str, str]]:
    if not TRANSLATIONS.exists():
        return {}
    return {int(row["source_row"]): row for row in read_csv(TRANSLATIONS)}


def build_rows(source: list[dict], translations: dict[int, dict[str, str]]) -> list[dict]:
    selected = select(source)
    missing = [
        row for row in selected
        if not translations.get(row["source_row"], {}).get("indonesian", "").strip()
    ]
    if missing:
        raise MissingTranslations(missing)
    return [
        {
            "case_id": f"s2d-{row['source_row']:04d}",
            "label": NOT_HIGH,
            "indonesian": translations[row["source_row"]]["indonesian"].strip(),
            "english": row["english"],
            "condition": row["condition"],
            "source_row": row["source_row"],
            "split": row["split"],
        }
        for row in selected
    ]


def main() -> None:
    source = read_source()
    translations = read_translations()
    try:
        rows = build_rows(source, translations)
    except MissingTranslations as error:
        for row in error.rows:
            translations.setdefault(
                row["source_row"], {column: row.get(column, "") for column in TRANSLATION_COLUMNS}
            )
        ordered = [translations[key] for key in sorted(translations)]
        write_csv(TRANSLATIONS, ordered, TRANSLATION_COLUMNS)
        sys.exit(f"{error}. Fill in {TRANSLATIONS} and run again.")

    write_csv(CASES, rows, CASE_COLUMNS)
    print(f"Wrote {len(rows)} cases to {CASES}")


if __name__ == "__main__":
    main()
