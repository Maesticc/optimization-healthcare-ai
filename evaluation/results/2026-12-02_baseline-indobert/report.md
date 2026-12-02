# Evaluation: 2026-12-02_baseline-indobert

- Model: `finished_triage_model`
- Date: 2026-12-02
- Code version: `dfe821b`
- Cases: ktas 1267, symptom2disease 140, vignettes 60

Each cell shows **AI only / AI + safety rules**. The second number is what the app shows.

## Cases with an expected risk level

| Dataset | Language | Cases | HIGH recall | 95% CI (final) | Missed emergencies | Accuracy | Under-triage | Over-triage |
|---|---|---:|---|---|---|---|---|---|
| ktas | indonesian | 1267 | 0% / 37% | 31%-43% | 246 / 155 | 35% / 39% | 29% / 22% | 36% / 39% |
| ktas | english | 1267 | 4% / 23% | 18%-28% | 236 / 190 | 39% / 39% | 33% / 27% | 28% / 33% |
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
| ktas | 64% / 59% |
| symptom2disease | 42% / 36% |
| vignettes | 48% / 60% |

Text-only ceiling for ktas: no text classifier can exceed 77% accuracy (Indonesian) or 77% (English), because identical texts carry different expected levels.

## Confusion matrices (AI + safety rules)

**ktas, indonesian** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 91 | 124 | 31 |
| MEDIUM | 43 | 322 | 122 |
| LOW | 11 | 445 | 78 |

**ktas, english** (rows: expected, columns: rated)

| | HIGH | MEDIUM | LOW |
|---|---:|---:|---:|
| HIGH | 56 | 144 | 46 |
| MEDIUM | 91 | 242 | 154 |
| LOW | 100 | 232 | 202 |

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
