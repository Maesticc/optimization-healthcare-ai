"""Training-data preparation. No PyTorch or downloaded data needed."""

from evaluation.build.ktas import KTAS_TO_RISK
from evaluation.datasets import read_csv
from training import build_dataset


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
