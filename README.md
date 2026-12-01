# 🚑 Smart Triage & Hospital Dispatch System

## Overview

Smart Triage & Hospital Dispatch System is an AI-powered healthcare application that assists emergency triage and hospital allocation. A fine-tuned Natural Language Processing (NLP) model classifies patient risk from a symptom description, a rule-based safety layer checks the model's output, and the app recommends an appropriate healthcare facility.

The application is built with Streamlit and uses a fine-tuned BERT model (Hugging Face Transformers) for symptom classification.

---

## ⚕️ Medical Disclaimer

This application is a **clinical decision-support aid only**. It does not replace assessment by qualified medical personnel. Model predictions may be wrong, including under-estimating the severity of genuinely critical conditions. Always confirm the risk level with a trained clinician before acting on any recommendation.

This project is intended for research, education, and demonstration purposes. It is **not** validated for real clinical deployment.

---

## Features

* 🤖 AI-based symptom risk assessment (Indonesian and English)
* 🛡️ Safety layer: red-flag symptom rules and asymmetric escalation
* 🧑‍⚕️ Clinician review gate and an always-available clinician override
* 🏥 Automated hospital recommendation by hospital class and capacity
* 🚑 Patient dispatch simulation
* 📍 Interactive hospital location map using Folium
* 📊 Hospital capacity dashboard and per-session event log

---

## How a Patient Is Assessed

```text
Symptom text
  → 1. Input check        (empty or too-short text is rejected)
  → 2. NLP model          (probability for LOW / MEDIUM / HIGH)
  → 3. Safety layer       (escalate to HIGH, or hold for clinician review)
  → 4. Clinician          (confirm or override the risk level)
  → 5. Hospital allocation and dispatch
```

### Risk Classification

The NLP model predicts one of the following categories:

* **HIGH_RISK**: critical conditions requiring immediate attention.
* **MEDIUM_RISK**: moderate conditions requiring prompt treatment.
* **LOW_RISK**: non-emergency conditions.

The app always shows both the **model's prediction** and the **final risk level**, together with who decided it (AI model, safety rules, or clinician).

### Safety Layer

The model on its own can be confidently wrong. For example, it labels *"chest pain and shortness of breath"* as MEDIUM_RISK with ~100% confidence, and nonsense such as *"banana"* as LOW_RISK with ~100% confidence. Because sending a critical patient to a lower level of care is far more dangerous than the reverse, the rules in `triage/safety.py` are deliberately asymmetric.

**Escalate to HIGH_RISK** (dispatch is still allowed):

* **Red-flag symptoms** in Indonesian or English: chest pain, not breathing, unconsciousness, stroke signs, severe bleeding, seizures, anaphylaxis, poisoning or overdose, self-harm, and penetrating trauma. Explicit negations such as *"tidak ada nyeri dada"* or *"no chest pain"* are ignored.
* **HIGH_RISK probability ≥ 15%**, even when another label has the highest score.

**Hold for clinician review** (dispatch is blocked until a clinician confirms):

* Model confidence below **70%**, unless the case was already escalated.
* Symptom text longer than the model's 512-token limit, so only the first part was assessed.
* A description of fewer than two words with no red flag. This catches non-medical input.

| Input | Model alone | After safety layer |
|---|---|---|
| `tidak sadarkan diri, tidak bernapas` | HIGH | HIGH |
| `batuk ringan sudah dua hari` | LOW | LOW |
| `chest pain and shortness of breath` | MEDIUM (100%) | **HIGH** (red flag) |
| `nyeri dada menjalar ke lengan kiri, keringat dingin` | MEDIUM (90%) | **HIGH** (red flag) |
| `banana` | LOW (100%) | LOW, **clinician review required** |

### Hospital Allocation

* **HIGH_RISK** tries class 1 hospitals first. Their UGD (emergency) beds are reserved for HIGH_RISK patients.
* **MEDIUM_RISK** tries class 2 first, then the nearest other class.
* **LOW_RISK** tries class 3 first and is **never sent to a class 1 hospital**, which keeps tertiary beds free for serious cases. When classes 2 and 3 are full, the app suggests referral to primary care.
* If a patient has to go to a less capable hospital than their risk level calls for, the app shows a warning.

Hospitals are configured in `data/hospitals.json`.

---

## Project Structure

```text
optimization-healthcare-ai/
│
├── st.py                    # Streamlit UI (entry point)
├── triage/
│   ├── safety.py            # input checks, red flags, escalation/review rules
│   ├── hospitals.py         # hospital model and allocation rules
│   └── model.py             # loads the model, returns class probabilities
├── data/
│   └── hospitals.json       # hospital list, classes, capacity, coordinates
├── tests/                   # pytest suite (unit, model regression, UI smoke)
├── finished_triage_model/   # fine-tuned BERT model (weights via Git LFS)
├── requirements.txt
├── requirements-dev.txt
└── pytest.ini
```

---

## Technologies Used

* Python
* Streamlit
* Hugging Face Transformers
* PyTorch
* Folium and Streamlit-Folium
* pytest

---

## Installation

### 1. Clone the Repository

The model weights are stored with [Git LFS](https://git-lfs.com/). Install it before cloning:

```bash
git lfs install
git clone https://github.com/Maesticc/optimization-healthcare-ai.git
cd optimization-healthcare-ai
```

If `finished_triage_model/model.safetensors` is only a few hundred bytes, run `git lfs pull`.

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Activate it on Mac/Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

```bash
streamlit run st.py
```

Streamlit opens the app in your browser. If it does not open automatically, visit `http://localhost:8501`.

The model and hospital data paths are resolved relative to `st.py`, so the app can be started from any directory.

---

## Usage

1. Enter the patient's name. This is optional, and an unknown name can be left blank.
2. Describe the patient's symptoms in Indonesian or English.
3. Click **Assess Patient**.
4. Review the final risk level, the model's prediction and any escalation.
5. If review is required, a clinician confirms or corrects the risk level. An override is available at any time.
6. Review the recommended hospital and click **Dispatch Patient**.
7. Monitor hospital capacity and the session log.

---

## Testing

```bash
pip install -r requirements-dev.txt

pytest                  # everything (loads the model, about 30 seconds)
pytest -m "not model"   # fast unit tests only (no PyTorch needed)
```

| Test file | What it checks |
|---|---|
| `tests/test_safety.py` | Red-flag detection (ID/EN), negations, input checks, escalation and review rules |
| `tests/test_hospitals.py` | Allocation order, UGD reservation, the LOW_RISK class 1 rule, downgrade warnings |
| `tests/test_model_regression.py` | The real model plus the safety layer on known emergencies and nonsense input |
| `tests/test_app.py` | Headless UI flows with Streamlit `AppTest`: escalation, review gate, override, dispatch |

GitHub Actions runs the fast unit tests on every push and pull request. The model regression tests are the guard rail for retraining: a new model must still pass them.

---

## Known Limitations

These are current constraints of the prototype:

* **Hospital capacity is per-session, not shared.** Capacity lives in Streamlit `session_state`, so each browser session has its own counters and everything resets on reload. A real deployment needs a shared database.
* **The model can be confidently wrong.** The safety layer reduces the risk of under-triage, but the confidence score is not calibrated and must not be read as a reliability guarantee.
* **Red-flag rules are keyword-based.** They catch common phrasings in Indonesian and English but can miss unusual wording, typos or other languages. They can also over-triage (for example, "riwayat stroke"). Negation handling covers explicit phrases only ("tidak ada", "tanpa", "no", "denies", "without").
* **Non-medical input is only partly detected.** One-word inputs are held for review, but longer nonsense text is not.
* **Symptom text is limited to 512 tokens.** Longer descriptions are truncated and held for clinician review.
* **Hospital selection ignores distance.** Coordinates are used only for the map.
* **No training data or evaluation results are included.** The model cannot be reproduced or independently evaluated from this repository.

---

## Future Improvements

* Publish the training data description, the training notebook and evaluation results, including HIGH_RISK recall
* Calibrate model confidence (for example, temperature scaling)
* Detect out-of-distribution input with sentence embeddings
* Shared database for hospital capacity and an audit log
* Distance- and GPS-based hospital recommendation, and ambulance routing
* Real-time hospital data and Electronic Health Record (EHR) integration

---

## Authors

Developed as an AI-assisted healthcare triage and hospital dispatch project utilizing Natural Language Processing and Machine Learning technologies.
