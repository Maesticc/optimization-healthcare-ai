# Evaluation: 2026-12-02_baseline-indobert-chest-rule

- Model: `finished_triage_model`, HIGH alert threshold 15%
- Date: 2026-12-02
- Code version: `0af430a + uncommitted changes`
- Cases: ktas-dev 528, ktas-test 739, symptom2disease-test 140, symptom2disease-dev 140, vignettes 60

Each cell shows **AI only / AI + safety rules**. The second number is what the app shows.

## Cases with an expected risk level

| Dataset | Language | Cases | HIGH recall | 95% CI (final) | Missed emergencies | Accuracy | Under-triage | Over-triage |
|---|---|---:|---|---|---|---|---|---|
| ktas-dev | indonesian | 528 | 0% / 59% | 50%-68% | 120 / 49 | 34% / 43% | 25% / 11% | 41% / 46% |
| ktas-dev | english | 528 | 8% / 62% | 54%-71% | 110 / 45 | 46% / 52% | 30% / 18% | 23% / 30% |
| ktas-test | indonesian | 739 | 0% / 56% | 48%-65% | 126 / 55 | 35% / 40% | 32% / 22% | 33% / 37% |
| ktas-test | english | 739 | 0% / 56% | 48%-65% | 126 / 55 | 34% / 39% | 35% / 22% | 30% / 39% |
| vignettes | indonesian | 60 | 55% / 100% | 84%-100% | 9 / 0 | 47% / 62% | 23% / 8% | 30% / 30% |
| vignettes | english | 60 | 65% / 100% | 84%-100% | 7 / 0 | 27% / 38% | 12% / 0% | 62% / 62% |

## Mild cases that must not be rated HIGH

| Dataset | Language | Cases | Rated HIGH (false alarm) | Final: HIGH / MEDIUM / LOW |
|---|---|---:|---|---|
| symptom2disease-test | indonesian | 140 | 24% / 29% | 41 / 82 / 17 |
| symptom2disease-test | english | 140 | 76% / 93% | 130 / 10 / 0 |
| symptom2disease-dev | indonesian | 140 | 30% / 39% | 55 / 68 / 17 |
| symptom2disease-dev | english | 140 | 78% / 92% | 129 / 11 / 0 |

## Same risk level in both languages

| Dataset | Agreement |
|---|---|
| ktas-dev | 61% / 57% |
| ktas-test | 67% / 69% |
| symptom2disease-test | 42% / 36% |
| symptom2disease-dev | 46% / 44% |
| vignettes | 48% / 63% |

Text-only ceiling for ktas-dev: no text classifier can exceed 79% accuracy (Indonesian) or 80% (English), because identical texts carry different expected levels.

Text-only ceiling for ktas-test: no text classifier can exceed 75% accuracy (Indonesian) or 75% (English), because identical texts carry different expected levels.

## Confusion matrices (AI + safety rules)

**ktas-dev, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 71 | 47 | 2 |
| MEDIUM | 25 | 144 | 11 |
| LOW | 1 | 215 | 12 |

**ktas-dev, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 75 | 32 | 13 |
| MEDIUM | 48 | 82 | 50 |
| LOW | 40 | 71 | 117 |

**ktas-test, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 71 | 26 | 29 |
| MEDIUM | 36 | 160 | 111 |
| LOW | 13 | 227 | 66 |

**ktas-test, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 71 | 23 | 32 |
| MEDIUM | 68 | 135 | 104 |
| LOW | 65 | 156 | 85 |

**vignettes, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 20 | 0 | 0 |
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
