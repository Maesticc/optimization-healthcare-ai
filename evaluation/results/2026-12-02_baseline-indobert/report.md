# Evaluation: 2026-12-02_baseline-indobert

- Model: `finished_triage_model`
- Date: 2026-12-02
- Code version: `3b915b9`
- Cases: ktas-dev 528, ktas-test 739, symptom2disease 140, vignettes 60

Each cell shows **AI only / AI + safety rules**. The second number is what the app shows.

## Cases with an expected risk level

| Dataset | Language | Cases | HIGH recall | 95% CI (final) | Missed emergencies | Accuracy | Under-triage | Over-triage |
|---|---|---:|---|---|---|---|---|---|
| ktas-dev | indonesian | 528 | 0% / 26% | 19%-34% | 120 / 89 | 34% / 37% | 25% / 19% | 41% / 44% |
| ktas-dev | english | 528 | 8% / 29% | 22%-38% | 110 / 85 | 46% / 47% | 30% / 26% | 23% / 28% |
| ktas-test | indonesian | 739 | 0% / 48% | 39%-56% | 126 / 66 | 35% / 40% | 32% / 24% | 33% / 36% |
| ktas-test | english | 739 | 0% / 17% | 11%-24% | 126 / 105 | 34% / 34% | 35% / 28% | 30% / 37% |
| vignettes | indonesian | 60 | 55% / 90% | 70%-97% | 9 / 2 | 47% / 58% | 23% / 12% | 30% / 30% |
| vignettes | english | 60 | 65% / 100% | 84%-100% | 7 / 0 | 27% / 38% | 12% / 0% | 62% / 62% |

## Mild cases that must not be rated HIGH

| Dataset | Language | Cases | Rated HIGH (false alarm) | Final: HIGH / MEDIUM / LOW |
|---|---|---:|---|---|
| symptom2disease | indonesian | 140 | 24% / 29% | 41 / 82 / 17 |
| symptom2disease | english | 140 | 76% / 93% | 130 / 10 / 0 |

## Same risk level in both languages

| Dataset | Agreement |
|---|---|
| ktas-dev | 61% / 52% |
| ktas-test | 67% / 63% |
| symptom2disease | 42% / 36% |
| vignettes | 48% / 60% |

Text-only ceiling for ktas-dev: no text classifier can exceed 79% accuracy (Indonesian) or 80% (English), because identical texts carry different expected levels.

Text-only ceiling for ktas-test: no text classifier can exceed 75% accuracy (Indonesian) or 75% (English), because identical texts carry different expected levels.

## Confusion matrices (AI + safety rules)

**ktas-dev, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 31 | 87 | 2 |
| MEDIUM | 17 | 152 | 11 |
| LOW | 0 | 216 | 12 |

**ktas-dev, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 35 | 71 | 14 |
| MEDIUM | 35 | 95 | 50 |
| LOW | 40 | 71 | 117 |

**ktas-test, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 60 | 37 | 29 |
| MEDIUM | 26 | 170 | 111 |
| LOW | 11 | 229 | 66 |

**ktas-test, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 21 | 73 | 32 |
| MEDIUM | 56 | 147 | 104 |
| LOW | 60 | 161 | 85 |

**vignettes, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 18 | 2 | 0 |
| MEDIUM | 6 | 9 | 5 |
| LOW | 5 | 7 | 8 |

**vignettes, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 20 | 0 | 0 |
| MEDIUM | 18 | 2 | 0 |
| LOW | 13 | 6 | 1 |

## How to read this

- **HIGH recall**: share of real emergencies rated HIGH_RISK. The most important number.
- **Missed emergencies**: expected HIGH but rated MEDIUM or LOW.
- **Under-/over-triage**: rated less / more urgent than expected, over all cases.
- **False alarm**: a mild case rated HIGH_RISK.
- **Agreement**: the same case got the same level in Indonesian and English.
- KTAS labels come from triage experts who also saw vital signs, which the text does not contain. Vignette labels are drafts that still need clinician review.
