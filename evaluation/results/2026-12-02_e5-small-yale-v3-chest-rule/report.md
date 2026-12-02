# Evaluation: 2026-12-02_e5-small-yale-v3-chest-rule

- Model: `e5-small-yale-v3`, HIGH alert threshold 21%
- Date: 2026-12-02
- Code version: `0af430a + uncommitted changes`
- Cases: ktas-dev 528, ktas-test 739, symptom2disease-test 140, symptom2disease-dev 140, vignettes 60

Each cell shows **AI only / AI + safety rules**. The second number is what the app shows.

## Gate vs `2026-12-02_baseline-indobert-chest-rule`: FAILED

20 of 21 checks passed. On the final decision, HIGH recall and agreement must not go down, and under-triage and false alarms must not go up, for every dataset and language.

| Dataset | Language | Metric | Baseline | Now | Result |
|---|---|---|---|---|---|
| ktas-dev | indonesian | high_recall | 59% | 91% | ok |
| ktas-dev | indonesian | under_triage | 11% | 12% | **FAIL** |
| ktas-dev | english | high_recall | 62% | 91% | ok |
| ktas-dev | english | under_triage | 18% | 9% | ok |
| ktas-dev | both | agreement | 57% | 83% | ok |
| ktas-test | indonesian | high_recall | 56% | 87% | ok |
| ktas-test | indonesian | under_triage | 22% | 8% | ok |
| ktas-test | english | high_recall | 56% | 90% | ok |
| ktas-test | english | under_triage | 22% | 4% | ok |
| ktas-test | both | agreement | 69% | 89% | ok |
| symptom2disease-test | indonesian | false_alarm | 29% | 23% | ok |
| symptom2disease-test | english | false_alarm | 93% | 13% | ok |
| symptom2disease-test | both | agreement | 36% | 64% | ok |
| symptom2disease-dev | indonesian | false_alarm | 39% | 20% | ok |
| symptom2disease-dev | english | false_alarm | 92% | 19% | ok |
| symptom2disease-dev | both | agreement | 44% | 68% | ok |
| vignettes | indonesian | under_triage | 8% | 3% | ok |
| vignettes | both | agreement | 63% | 80% | ok |

## Cases with an expected risk level

| Dataset | Language | Cases | HIGH recall | 95% CI (final) | Missed emergencies | Accuracy | Under-triage | Over-triage |
|---|---|---:|---|---|---|---|---|---|
| ktas-dev | indonesian | 528 | 67% / 91% | 84%-95% | 40 / 11 | 56% / 55% | 18% / 12% | 27% / 33% |
| ktas-dev | english | 528 | 77% / 91% | 84%-95% | 28 / 11 | 58% / 56% | 12% / 9% | 30% / 35% |
| ktas-test | indonesian | 739 | 31% / 87% | 79%-91% | 87 / 17 | 55% / 50% | 17% / 8% | 28% / 42% |
| ktas-test | english | 739 | 75% / 90% | 83%-94% | 32 / 13 | 60% / 48% | 6% / 4% | 34% / 48% |
| vignettes | indonesian | 60 | 85% / 100% | 84%-100% | 3 / 0 | 80% / 80% | 8% / 3% | 12% / 17% |
| vignettes | english | 60 | 90% / 100% | 84%-100% | 2 / 0 | 85% / 87% | 3% / 0% | 12% / 13% |

## Mild cases that must not be rated HIGH

| Dataset | Language | Cases | Rated HIGH (false alarm) | Final: HIGH / MEDIUM / LOW |
|---|---|---:|---|---|
| symptom2disease-test | indonesian | 140 | 12% / 23% | 32 / 83 / 25 |
| symptom2disease-test | english | 140 | 9% / 13% | 18 / 101 / 21 |
| symptom2disease-dev | indonesian | 140 | 13% / 20% | 28 / 86 / 26 |
| symptom2disease-dev | english | 140 | 12% / 19% | 26 / 89 / 25 |

## Same risk level in both languages

| Dataset | Agreement |
|---|---|
| ktas-dev | 84% / 83% |
| ktas-test | 71% / 89% |
| symptom2disease-test | 72% / 64% |
| symptom2disease-dev | 69% / 68% |
| vignettes | 80% / 80% |

Text-only ceiling for ktas-dev: no text classifier can exceed 79% accuracy (Indonesian) or 80% (English), because identical texts carry different expected levels.

Text-only ceiling for ktas-test: no text classifier can exceed 75% accuracy (Indonesian) or 75% (English), because identical texts carry different expected levels.

## Confusion matrices (AI + safety rules)

**ktas-dev, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 109 | 6 | 5 |
| MEDIUM | 95 | 32 | 53 |
| LOW | 49 | 31 | 148 |

**ktas-dev, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 109 | 5 | 6 |
| MEDIUM | 103 | 41 | 36 |
| LOW | 35 | 49 | 144 |

**ktas-test, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 109 | 4 | 13 |
| MEDIUM | 156 | 110 | 41 |
| LOW | 69 | 87 | 150 |

**ktas-test, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 113 | 4 | 9 |
| MEDIUM | 178 | 113 | 16 |
| LOW | 96 | 79 | 131 |

**vignettes, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 20 | 0 | 0 |
| MEDIUM | 5 | 13 | 2 |
| LOW | 1 | 4 | 15 |

**vignettes, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 20 | 0 | 0 |
| MEDIUM | 4 | 16 | 0 |
| LOW | 0 | 4 | 16 |

## How to read this

- **HIGH recall**: share of real emergencies rated HIGH_RISK. The most important number.
- **Missed emergencies**: expected HIGH but rated MEDIUM or LOW.
- **Under-/over-triage**: rated less / more urgent than expected, over all cases.
- **False alarm**: a mild case rated HIGH_RISK.
- **Agreement**: the same case got the same level in Indonesian and English.
- KTAS labels come from triage experts who also saw vital signs, which the text does not contain. Vignette labels are drafts that still need clinician review.
