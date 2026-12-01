# 🚑 Smart Triage & Hospital Dispatch System

## Overview

Smart Triage & Hospital Dispatch System is an AI-powered healthcare application that assists emergency triage and hospital allocation. A fine-tuned Natural Language Processing (NLP) model classifies patient risk from a symptom description, a rule-based safety layer checks the model's output, and the app recommends an appropriate healthcare facility.

The application is built with Streamlit and uses a fine-tuned BERT model (Hugging Face Transformers) for symptom classification.

---

## ⚕️ Medical Disclaimer

This application is a **clinical decision-support aid only**. It does not replace assessment by qualified medical personnel. Model predictions may be wrong, including under-estimating the severity of genuinely critical conditions. Always confirm the risk level with a trained clinician before acting on any recommendation.

This project is intended for research, education, and demonstration purposes. It is **not** validated for real clinical deployment.

### Privacy

Use **fictional or anonymised cases only**. The app has no authentication, no access control and no data-retention policy. A public deployment such as Streamlit Community Cloud runs on infrastructure you do not control. Real patient data would require a privacy and legal assessment first, for example under Indonesia's Personal Data Protection Law (UU PDP), as well as suitable hosting.

---

## Features

* 🤖 AI-based symptom risk assessment (Indonesian and English)
* 🛡️ Safety layer: RED and CAUTION symptom rules and asymmetric escalation
* 🧑‍⚕️ Clinician review gate and an always-available clinician override (a reason is required to lower a risk level)
* 🆘 Manual-triage mode that keeps working when the AI model fails
* ✅ Operator acknowledgement before every dispatch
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
  → 5. Hospital allocation, operator acknowledgement and dispatch
```

### Risk Classification

The NLP model predicts one of the following categories:

* **HIGH_RISK**: critical conditions requiring immediate attention.
* **MEDIUM_RISK**: moderate conditions requiring prompt treatment.
* **LOW_RISK**: non-emergency conditions.

The app always shows both the **model's prediction** and the **final risk level**, together with who decided it (AI model, safety rules, or clinician).

### Safety Layer

The model on its own can be confidently wrong. For example, it labels *"chest pain and shortness of breath"* as MEDIUM_RISK with ~100% confidence, and nonsense such as *"banana"* as LOW_RISK with ~100% confidence. Because sending a critical patient to a lower level of care is far more dangerous than the reverse, the rules in `triage/safety.py` are deliberately asymmetric.

**Escalate to HIGH_RISK:**

* **RED symptoms** in Indonesian or English, including colloquial phrasings such as *"napasnya megap-megap"* or *"tangan kiri mendadak lemes"*. The groups are:
  * cardiac arrest, chest pain, not breathing or severe breathlessness, choking with a blocked airway, unconsciousness
  * stroke signs (face, speech or one-sided weakness) with a sudden or recent onset, or two different signs together
  * sudden severe headache, severe bleeding, seizures, anaphylaxis
  * poisoning or overdose, including swallowing 10+ tablets or a handful of pills
  * active suicidal intent, plan or means, and penetrating trauma
* **HIGH_RISK probability ≥ 15%**, even when another label has the highest score.

**Hold for clinician review:**

* **CAUTION symptoms**:
  * breathing difficulty (*"susah napas"*, *"sesak"*)
  * food or wild-mushroom poisoning
  * passive suicidal thoughts (*"pengin mati aja"*)
  * a choking episode without a blocked airway
  * a single stroke sign with no clear onset or described as long-standing (*"bicara pelo dari kecil"*, *"tangan kiri lemes habis olahraga"*)
* Model confidence below **70%**.
* Symptom text longer than the model's 512-token limit, so only the first part was assessed.
* A description of fewer than two words with no RED symptom. This catches non-medical input.
* The AI model is unavailable (see Manual Triage Mode below).

**Policy:** a final HIGH_RISK never blocks dispatch. A review can only lead to a downgrade, so blocking a HIGH case would only delay care. Review applies only when the final risk is below HIGH.

**Negation:** a symptom is ignored only when a negation directly precedes it, optionally with neutral filler words. Examples: *"tidak nyeri dada"*, *"tidak ada (keluhan) nyeri dada"*, *"tidak pernah pingsan"*, *"does not have chest pain"*, *"no (history of) stroke"*.

Any other word ends the negation, so *"collapsed without warning, not breathing"* still escalates. Phrases where the negation is part of the emergency still escalate too: *"tidak bernapas"*, *"tidak lagi bernapas"*, *"not responding"*, *"tidak berhenti kejang"*.

| Input | Model alone | After safety layer |
|---|---|---|
| `tidak sadarkan diri, tidak bernapas` | HIGH | HIGH |
| `batuk ringan sudah dua hari` | LOW | LOW |
| `chest pain and shortness of breath` | MEDIUM (100%) | **HIGH** (RED symptom) |
| `nyeri dada menjalar ke lengan kiri, keringat dingin` | MEDIUM (90%) | **HIGH** (RED symptom) |
| `bapak susah napas dari tadi` | LOW (100%) | LOW, **clinician review required** (CAUTION symptom) |
| `aku capek, pengin mati aja` | LOW (100%) | LOW, **clinician review required** (CAUTION symptom) |
| `banana` | LOW (100%) | LOW, **clinician review required** |

### Clinician Decisions and Dispatch

* A clinician can override the risk level at any time. **Lowering** a risk level requires a written reason. Raising it does not.
* Every dispatch requires an operator to tick *"I have reviewed this assessment"*. An optional operator name is written to the session log, marked as self-reported. There is no authentication.
* Every assessment, clinician decision and dispatch is recorded in the session log.

### Manual Triage Mode

If the model cannot be loaded, or inference fails for a patient, the app keeps working. RED symptom rules still run, so *"tidak bernapas"* is still HIGH_RISK. Otherwise, a clinician must choose the risk level before dispatch.

A failed model load is remembered, so the app does not retry the heavy load on every click. Use the **Retry loading the AI model** button after fixing the cause.

### Hospital Allocation

* **HIGH_RISK** tries class 1 hospitals first. Their UGD (emergency) beds are reserved for HIGH_RISK patients.
* **MEDIUM_RISK** tries class 2 first, then class 1 (more capable) before class 3. Distance is not considered.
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

### Deployment Notes (Streamlit Community Cloud)

* **Memory.** On Windows, the Python process needed about **770 MB of working memory** after loading the model and running inference, before Streamlit server overhead. Hosted apps have a memory limit, so watch for crashes or restarts after deploying.
  * Loading the model in `bfloat16` cut the model's share from about 490 MB to **about 290 MB**.
  * On 16 test inputs it produced the same labels as `float32`, with a maximum probability difference of 0.006.
  * This is not enabled by default, because bfloat16 speed on CPU depends on the server's processor.
* **Model download.** Every fresh clone downloads the ~500 MB weights from Git LFS, which counts against the repository owner's monthly LFS bandwidth quota. Hosting the model on the Hugging Face Hub avoids this.
* **Python version.** CI runs the safety, allocation and UI tests on Python 3.13 and 3.14. PyTorch and the real model are only tested locally.

---

## Usage

1. Optionally enter a fictional name or alias. It can be left blank.
2. Describe the patient's symptoms in Indonesian or English.
3. Click **Assess Patient**.
4. Review the final risk level, the model's prediction and any escalation.
5. If review is required, a clinician confirms or corrects the risk level. An override is available at any time, and lowering a risk level requires a reason.
6. Review the recommended hospital, tick the confirmation box and click **Dispatch Patient**.
7. Monitor hospital capacity and the session log.

---

## Testing

```bash
pip install -r requirements-dev.txt

pytest                  # everything (loads the model, about 30 seconds)
pytest -m "not model"   # no real model needed (no PyTorch, no Git LFS)
```

| Test file | What it checks |
|---|---|
| `tests/test_safety.py` | RED/CAUTION detection (ID/EN, colloquial), negation scope, input checks, escalation and review policy |
| `tests/test_hospitals.py` | Allocation order, UGD reservation, the LOW_RISK class 1 rule, downgrade warnings |
| `tests/test_app_fake.py` | UI flows with a fake model: escalation, review gate, override reason, acknowledgement, manual triage on model failure, capacity re-check |
| `tests/test_model_regression.py` | The real model plus the safety layer on known emergencies and nonsense input |
| `tests/test_app.py` | UI smoke tests wired to the real model |

GitHub Actions runs everything except the real-model tests on every push and pull request. The model regression tests are the guard rail for retraining: a new model must still pass them.

---

## Known Limitations

These are current constraints of the prototype:

* **Hospital capacity is per-session, not shared.** Capacity lives in Streamlit `session_state`, so each browser session has its own counters and everything resets on reload. A real deployment needs a shared database.
* **The model can be confidently wrong.** The safety layer reduces the risk of under-triage, but the confidence score is not calibrated and must not be read as a reliability guarantee.
* **Symptom rules are keyword-based.** They catch common phrasings in Indonesian and English, including some colloquial ones, but can never be complete. They can miss unusual wording, heavy typos, regional languages or other languages. They also flag some cases on purpose to stay on the safe side. *"Hampir pingsan"* escalates to HIGH. A bare *"sesak"* requires review, because the input field is for symptoms only and the model labels *"bapak sesak dari tadi"* LOW_RISK at 100%. Negation is only recognised when the cue directly precedes the symptom.
* **Non-medical input is only partly detected.** One-word inputs are held for review, but longer nonsense text is not.
* **Symptom text is limited to 512 tokens.** Longer descriptions are truncated and held for clinician review.
* **Hospital selection ignores distance.** Coordinates are used only for the map.
* **No training data or evaluation results are included.** The model cannot be reproduced or independently evaluated from this repository.

---

## Future Improvements

**Next step: an evaluation benchmark.** Build and freeze it before changing the model architecture:

* Write Indonesian and English text vignettes.
* Have each one labelled independently by about three emergency clinicians or triage nurses, using a text-only HIGH/MEDIUM/LOW rubric based on the target hospital's triage SOP / SPGDT. Don't map ESI or ATS directly, because they rely on vital signs and resources that the text does not contain.
* Adjudicate disagreements and report inter-rater agreement.
* Keep a development split and a final test split, with HIGH_RISK recall and its confidence interval as the headline metric.
* Call the result *vignette concordance*, not clinical validation.

Then, on that benchmark:

* Compare the current model with retrained IndoBERT, XLM-R and mDeBERTa models, and with a simple TF-IDF + linear baseline.
* Calibrate confidence (temperature scaling on a validation split) and tune a HIGH-recall-oriented threshold for deferring to a clinician.
* Detect out-of-distribution input, for example by embedding distance plus prediction entropy. A rejected input should mean clinician review, never LOW.
* Publish the training data description, training code and evaluation results.

Product:

* Shared database for hospital capacity and an audit log
* Distance- and GPS-based hospital recommendation, and ambulance routing
* Real-time hospital data and Electronic Health Record (EHR) integration

---

## Authors

Developed as an AI-assisted healthcare triage and hospital dispatch project utilizing Natural Language Processing and Machine Learning technologies.
