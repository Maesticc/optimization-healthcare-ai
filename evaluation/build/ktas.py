"""Rebuild `evaluation/data/ktas/cases.csv` from the published KTAS spreadsheet.

Source: Moon SH, Shim JL, Park KS, Park CS (2019). Triage accuracy and causes
of mistriage using the Korean Triage and Acuity Scale. PLOS ONE 14(9):
e0216972. S1 Appendix, CC BY 4.0. https://doi.org/10.1371/journal.pone.0216972

Every chief complaint needs a row in `translations.csv` with a readable
English version (abbreviations written out) and an Indonesian version.
Complaints without one are added there with empty columns and the build
stops, so they can be filled in first.

Each case is put in the `dev` or `test` split. Rules and thresholds may only
be tuned by looking at `dev`; `test` measures the result. Complaints that
share an English or Indonesian text always land in the same split, so a fix
for one wording cannot leak into the test half.

Run from the repository root (needs openpyxl, see requirements-dev.txt):

    python -m evaluation.build.ktas
"""

from __future__ import annotations

import hashlib
import sys
from collections import defaultdict

from evaluation.datasets import DATA_DIR, read_csv, write_csv
from triage.safety import HIGH, LOW, MEDIUM

KTAS_DIR = DATA_DIR / "ktas"
SOURCE = KTAS_DIR / "source" / "pone.0216972.s001.xlsx"
TRANSLATIONS = KTAS_DIR / "translations.csv"
CASES = KTAS_DIR / "cases.csv"

# KTAS 1-2 need immediate care, 3 is urgent, 4-5 can wait.
KTAS_TO_RISK = {1: HIGH, 2: HIGH, 3: MEDIUM, 4: LOW, 5: LOW}

SPLIT_SEED = "ktas-split-v1"

TRANSLATION_COLUMNS = ["complaint", "english", "indonesian"]
CASE_COLUMNS = [
    "case_id", "label", "indonesian", "english",
    "ktas_expert", "ktas_nurse", "complaint", "split",
]


class MissingTranslations(Exception):
    def __init__(self, complaints: list[str]):
        super().__init__(f"{len(complaints)} complaints have no translation")
        self.complaints = complaints


def read_source() -> list[dict]:
    from openpyxl import load_workbook  # only needed to rebuild

    sheet = load_workbook(SOURCE, read_only=True, data_only=True).worksheets[0]
    rows = [r for r in sheet.iter_rows(values_only=True) if any(v is not None for v in r)]
    header = [str(name).strip() for name in rows[0]]
    return [dict(zip(header, row)) for row in rows[1:]]


def complaint_of(row: dict) -> str:
    return " ".join(str(row["Chief_complain"]).split())


def read_translations() -> dict[str, dict[str, str]]:
    if not TRANSLATIONS.exists():
        return {}
    return {row["complaint"]: row for row in read_csv(TRANSLATIONS)}


def build_rows(source: list[dict], translations: dict[str, dict[str, str]]) -> list[dict]:
    missing = sorted(
        {complaint_of(row) for row in source}
        - {
            complaint
            for complaint, row in translations.items()
            if row["english"].strip() and row["indonesian"].strip()
        },
        key=str.casefold,
    )
    if missing:
        raise MissingTranslations(missing)

    rows = []
    for number, row in enumerate(source, start=1):
        complaint = complaint_of(row)
        translation = translations[complaint]
        rows.append({
            "case_id": f"ktas-{number:04d}",
            "label": KTAS_TO_RISK[int(row["KTAS_expert"])],
            "indonesian": translation["indonesian"].strip(),
            "english": translation["english"].strip(),
            "ktas_expert": int(row["KTAS_expert"]),
            "ktas_nurse": int(row["KTAS_RN"]),
            "complaint": complaint,
        })
    for row, split in zip(rows, assign_splits(rows)):
        row["split"] = split
    return rows


def _normalised(text: str) -> str:
    return " ".join(text.casefold().split())


def assign_splits(rows: list[dict]) -> list[str]:
    """`dev` or `test` for each row, keeping rows that share a text together.

    Rows are linked when they share an English or an Indonesian text (union
    find), and each linked group is assigned by a hash of its name, so the
    split does not depend on row order or Python version.
    """
    parent: dict[str, str] = {}

    def root(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    keys = []
    for row in rows:
        english = "en:" + _normalised(row["english"])
        indonesian = "id:" + _normalised(row["indonesian"])
        parent[root(english)] = root(indonesian)
        keys.append(english)

    members: dict[str, list[str]] = defaultdict(list)
    for key in list(parent):
        members[root(key)].append(key)
    group_name = {group: min(keys_in_group) for group, keys_in_group in members.items()}

    splits = []
    for key in keys:
        digest = hashlib.sha256(f"{SPLIT_SEED}:{group_name[root(key)]}".encode()).hexdigest()
        splits.append("dev" if int(digest, 16) % 2 == 0 else "test")
    return splits


def main() -> None:
    source = read_source()
    translations = read_translations()
    try:
        rows = build_rows(source, translations)
    except MissingTranslations as error:
        for complaint in error.complaints:
            translations.setdefault(
                complaint, {"complaint": complaint, "english": "", "indonesian": ""}
            )
        ordered = sorted(translations.values(), key=lambda r: r["complaint"].casefold())
        write_csv(TRANSLATIONS, ordered, TRANSLATION_COLUMNS)
        sys.exit(f"{error}. Fill in {TRANSLATIONS} and run again.")

    write_csv(CASES, rows, CASE_COLUMNS)
    print(f"Wrote {len(rows)} cases to {CASES}")


if __name__ == "__main__":
    main()
