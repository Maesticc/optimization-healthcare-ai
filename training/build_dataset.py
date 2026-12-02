"""Build bilingual training sentences from the Yale emergency-department data.

Source: Hong WS, Haimovich AD, Taylor RA (2018). Predicting hospital admission
at emergency department triage using machine learning. PLOS ONE 13(7):
e0201016. https://doi.org/10.1371/journal.pone.0201016. The de-identified data
comes from https://github.com/yaleemmlc/admissionprediction, re-hosted as
parquet on Hugging Face (kondratevakate/hospital-triage-and-patient-history-data).
It has no licence file and the authors ask that all use cites the paper, so
the raw file is downloaded locally and never committed.

Every visit has an ESI triage level and up to 200 chief-complaint categories.
`data/yale/complaints.csv` turns each category into English and Indonesian.
Each sampled visit becomes one English and one Indonesian sentence with the
same template, so the two languages learn the same answer. The same templates
are used at every risk level, short and long, so text length cannot predict
the level. ESI 1-2 is HIGH_RISK, 3 is MEDIUM_RISK and 4-5 is LOW_RISK, as for
KTAS in evaluation/. The evaluation sets are never used here.

The Yale data has only complaint names, so the model cannot learn from it that
"swollen joints for months" is not "a hot swollen joint with fever". The
hand-written stories in `data/stories.csv` add that context: 100 topics, each
told as a mild (LOW), an urgent (MEDIUM) and an emergency (HIGH) case in both
languages. Their labels are the author's drafts and still need clinician
review. Whole topics are held out for validation, and the training stories are
repeated, as a few hundred sit next to tens of thousands of template sentences.

Run from the repository root:

    python -m training.build_dataset                  # downloads the data once
    python -m training.build_dataset --per-label 4000
    python -m training.build_dataset --story-repeats 0   # without the stories
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

from evaluation.datasets import LANGUAGES, read_csv, write_csv
from training.arguments import non_negative_int, open_fraction, positive_int
from triage.safety import HIGH, LOW, MEDIUM, RISK_LEVELS

HERE = Path(__file__).resolve().parent
YALE_DIR = HERE / "data" / "yale"
RAW = YALE_DIR / "raw" / "full_data.parquet"
RAW_URL = (
    "https://huggingface.co/datasets/kondratevakate/"
    "hospital-triage-and-patient-history-data/resolve/main/full_data.parquet"
)
COMPLAINTS = YALE_DIR / "complaints.csv"
STORIES = HERE / "data" / "stories.csv"
STORY_VAL_TOPICS = 10
OUT_DIR = HERE / "data" / "generated"

ESI_TO_RISK = {"1": HIGH, "2": HIGH, "3": MEDIUM, "4": LOW, "5": LOW}
SEED = 2026
COLUMNS = ["visit_id", "label", "language", "template", "text"]

# (English, Indonesian) pairs. {c}: the complaints, {C}: the same, capitalised,
# {who}/{Who}: a relative, {He}: the matching pronoun.
TEMPLATES = [
    ("{c}", "{c}"),
    ("{C}.", "{C}."),
    ("Patient with {c}.", "Pasien dengan keluhan {c}."),
    ("Patient complains of {c}.", "Pasien mengeluh {c}."),
    ("Reason for visit: {c}.", "Alasan datang: {c}."),
    ("I have {c}.", "Saya mengalami {c}."),
    ("{Who} has {c}.", "{Who_id} mengalami {c}."),
    ("Please help, {who} has {c}.", "Tolong, {who_id} mengalami {c}."),
    ("Hi, {c}. Is this serious?", "Halo, {c}. Apakah ini berbahaya?"),
    (
        "Hello, I need some advice. I have {c}. What should I do?",
        "Halo, saya mau tanya. Saya mengalami {c}. Apa yang harus saya lakukan?",
    ),
    (
        "{C}. I am worried and would like to know whether I need to go to the hospital.",
        "{C}. Saya khawatir dan ingin tahu apakah saya perlu ke rumah sakit.",
    ),
    (
        "Good evening. I am asking on behalf of {who}. {He} has {c}, and we are not "
        "sure what to do. Please help.",
        "Selamat malam. Saya bertanya untuk {who_id}. Beliau mengalami {c}, dan kami "
        "tidak tahu harus berbuat apa. Mohon bantuannya.",
    ),
]

# (English, pronoun, Indonesian)
RELATIVES = [
    ("my father", "He", "bapak saya"),
    ("my mother", "She", "ibu saya"),
    ("my husband", "He", "suami saya"),
    ("my wife", "She", "istri saya"),
    ("my grandfather", "He", "kakek saya"),
    ("my grandmother", "She", "nenek saya"),
    ("my son", "He", "anak laki-laki saya"),
    ("my daughter", "She", "anak perempuan saya"),
]


def read_complaints() -> dict[str, tuple[str, str]]:
    """Category column -> (English, Indonesian), for the categories marked use=yes."""
    return {
        row["column"]: (row["english"], row["indonesian"])
        for row in read_csv(COMPLAINTS)
        if row["use"] == "yes"
    }


def join(phrases: list[str], word: str) -> str:
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + f" {word} " + phrases[-1]


def capitalise(text: str) -> str:
    return text[:1].upper() + text[1:]


def render(english: list[str], indonesian: list[str], template: int, relative: int) -> tuple[str, str]:
    """The same visit as an English and an Indonesian sentence."""
    en_template, id_template = TEMPLATES[template]
    who, pronoun, who_id = RELATIVES[relative]
    en_c, id_c = join(english, "and"), join(indonesian, "dan")
    en = en_template.format(c=en_c, C=capitalise(en_c), who=who, Who=capitalise(who), He=pronoun)
    idn = id_template.format(c=id_c, C=capitalise(id_c), who_id=who_id, Who_id=capitalise(who_id))
    return en, idn


def load_visits():
    """Labels and usable complaint flags for every visit (pandas, numpy)."""
    import pyarrow.parquet as pq

    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading the Yale data (65 MB) to {RAW} ...")
        urllib.request.urlretrieve(RAW_URL, RAW)

    complaints = read_complaints()
    all_columns = [
        name for name in pq.ParquetFile(RAW).schema_arrow.names if name.startswith("cc_")
    ]
    listed = {row["column"] for row in read_csv(COMPLAINTS)}
    unknown = sorted({name[3:] for name in all_columns} - listed)
    if unknown:
        raise SystemExit(f"complaints.csv is missing: {', '.join(unknown)}")

    usable = [name for name in all_columns if name[3:] in complaints]
    frame = pq.read_table(RAW, columns=["esi", *usable]).to_pandas()
    flags = frame[usable].fillna(0).to_numpy(dtype="int8")
    labels = frame["esi"].map(ESI_TO_RISK)
    return [name[3:] for name in usable], flags, labels, complaints


def read_stories() -> list[dict]:
    return read_csv(STORIES)


def story_rows(stories: list[dict], repeats: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Training and validation rows from the hand-written stories.

    Whole topics go to validation, so the mild and the emergency version of
    the same complaint never sit on both sides. `repeats` 0 leaves them out.
    """
    if repeats == 0:
        return [], []
    topics = sorted({story["topic"] for story in stories})
    held_out = set(random.Random(seed).sample(topics, min(STORY_VAL_TOPICS, len(topics) - 1)))
    train, val = [], []
    for story in stories:
        rows = [
            {"visit_id": story["story_id"], "label": story["label"], "language": language,
             "template": "story", "text": story[language]}
            for language in LANGUAGES
        ]
        if story["topic"] in held_out:
            val += rows
        else:
            train += rows * repeats
    return train, val


def validation_count(visits: int, val_share: float) -> int:
    """How many visits go to validation; both sets must keep at least one."""
    count = round(visits * val_share)
    if not 0 < count < visits:
        raise SystemExit(
            f"A validation share of {val_share} of {visits} visits leaves the training "
            "or validation set empty. Use more visits or another --val-share."
        )
    return count


def build(
    per_label: int, val_share: float, seed: int, story_repeats: int
) -> tuple[list[dict], list[dict], dict]:
    import numpy as np

    names, flags, labels, complaints = load_visits()
    usable = (flags.sum(axis=1) > 0) & labels.notna().to_numpy()
    rng = random.Random(seed)

    sampled = []
    for label in RISK_LEVELS:
        pool = np.flatnonzero(usable & (labels == label).to_numpy()).tolist()
        sampled += [(index, label) for index in rng.sample(pool, min(per_label, len(pool)))]
    rng.shuffle(sampled)

    val_count = validation_count(len(sampled), val_share)
    train, val = [], []
    for position, (index, label) in enumerate(sampled):
        columns = [names[j] for j in np.flatnonzero(flags[index])]
        rng.shuffle(columns)
        english = [complaints[c][0] for c in columns]
        indonesian = [complaints[c][1] for c in columns]
        template = rng.randrange(len(TEMPLATES))
        en, idn = render(english, indonesian, template, rng.randrange(len(RELATIVES)))
        target = val if position < val_count else train
        for language, text in (("english", en), ("indonesian", idn)):
            target.append({
                "visit_id": int(index), "label": label, "language": language,
                "template": template, "text": text,
            })

    story_train, story_val = story_rows(read_stories(), story_repeats, seed)
    train += story_train
    val += story_val

    summary = {
        "visits_available": int(usable.sum()),
        "visits_sampled": len(sampled),
        "per_label": dict(Counter(label for _, label in sampled)),
        "train_rows": len(train),
        "val_rows": len(val),
        "story_rows": {"train": len(story_train), "val": len(story_val), "repeats": story_repeats},
        "seed": seed,
    }
    return train, val, summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-label", type=positive_int, default=8000,
                        help="visits sampled per risk level (each gives 2 sentences)")
    parser.add_argument("--val-share", type=open_fraction, default=0.05,
                        help="share of the visits kept for validation")
    parser.add_argument("--story-repeats", type=non_negative_int, default=4,
                        help="times each training story is used (0 leaves the stories out)")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train, val, summary = build(args.per_label, args.val_share, args.seed, args.story_repeats)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUT_DIR / "train.csv", train, COLUMNS)
    write_csv(OUT_DIR / "val.csv", val, COLUMNS)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_DIR / 'train.csv'} and {OUT_DIR / 'val.csv'}")


if __name__ == "__main__":
    main()
