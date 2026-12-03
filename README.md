# 🚑 Smart Triage & Hospital Dispatch

Smart Triage & Hospital Dispatch helps an emergency operator decide **how urgent a patient is** and **which hospital in Jakarta to send them to**.

The operator types the patient's complaint in everyday Indonesian or English, for example *"dada saya sakit dan keringat dingin"*. The app then:

1. rates the urgency,
2. checks it against safety rules,
3. recommends a suitable hospital nearby,
4. shows the route on a map.

> ⚕️ **Demo for learning and research only.** The app supports decisions but does not replace a doctor or nurse. Always use fictional or anonymised cases, never real patient data.

---

## What the App Does

* 🗣️ **Understands Indonesian and English**, including casual wording such as *"napasnya megap-megap"*.
* 🚦 **Rates urgency** as High, Medium or Low.
* 🛡️ **Double-checks with safety rules.** Danger signs such as chest pain, stroke signs or not breathing always count as High.
* 🧑‍⚕️ **Leaves the final decision to a clinician**, who can confirm or change the urgency at any time.
* 🏥 **Recommends a hospital**: one with the right level of care, as close as possible, or a specialist hospital when it fits the case.
* 🚨 **Lists the 3 nearest emergency departments** for first treatment.
* 📍 **Shows the patient on a map.** The location comes from the device, an address search or a click on the map. The map also shows the driving route and travel time.
* 🗺️ **Opens the route in Google Maps** to see live traffic.
* 📝 **Keeps a log** of every assessment, decision and dispatch in the session.

---

## How It Works

```text
Describe the patient
   → AI rates the urgency
   → Safety rules double-check
   → Clinician confirms
   → Hospital is chosen
   → Operator confirms the dispatch
```

1. **Describe the patient.** The operator writes the complaint in their own words.
2. **The AI rates the urgency** as High, Medium or Low, and shows how confident it is.
3. **The safety rules double-check.**
   * Serious danger signs always make the case High. These include chest pain, stroke signs, not breathing, unconsciousness, heavy bleeding, a severe allergic reaction, an overdose and suicidal intent.
   * Some cases need a clinician to confirm first:
     * the AI is unsure,
     * the text mentions a warning sign such as shortness of breath,
     * the text does not look like a symptom description.
4. **A clinician has the final say.** They can raise or lower the urgency. Lowering it requires a written reason.
5. **The app chooses a hospital** and draws the route from the patient.
6. **The operator confirms** the dispatch, and it is written to the log.

If the AI model cannot be loaded, the app keeps working: the safety rules still run, and a clinician sets the urgency.

---

## How the Hospital Is Chosen

**1. The right level of hospital for the urgency**

| Urgency | Hospital level |
|---|---|
| 🔴 High | Class A, the most complete hospitals (e.g. RSCM, RSPAD) |
| 🟠 Medium | Class B first, then Class A, then Class C or D |
| 🟢 Low | Class C or D first, then Class B. Never Class A, so those beds stay free for serious cases |

**2. The closest one by driving time.** Among hospitals of the right level, the nearest one with a free bed wins. If it is full, the next nearest is used.

**3. A specialist hospital when the case calls for one**

| Danger sign | Specialist hospital |
|---|---|
| Chest pain | RS Jantung dan Pembuluh Darah Harapan Kita |
| Stroke signs, sudden severe headache | RS Pusat Otak Nasional |
| Seriously ill young baby | RSAB Harapan Kita |
| Suicidal intent or plan, with no injury or overdose | RSJ Dr. Soeharto Heerdjan or RSKD Duren Sawit |

The specialist is chosen only if it is no more than **15 minutes farther** than the regular choice, because reaching care quickly matters more. Life-threatening cases always go to the regular choice, for example when the patient is not breathing, is unconscious, is bleeding heavily or has taken an overdose.

The app explains its choice on screen, with the travel time to both hospitals.

---

## Hospitals in the App

The app uses 19 real hospitals in Jakarta, all with an emergency department. The number of free beds is simulated for the demo.

| Type | Hospitals |
|---|---|
| Class A | RSUPN Dr. Cipto Mangunkusumo, RSPAD Gatot Soebroto, RSUD Tarakan, RSUP Fatmawati, RSUP Persahabatan |
| Class B | RSUD Koja, RSUD Cengkareng, RSUD Pasar Minggu, RSUD Budhi Asih, RSUD Pasar Rebo |
| Class C / D | RSUD Tebet, RSUD Tugu Koja, RSUD Tanah Abang, RSUD Kemayoran |
| Specialist | RS Jantung Harapan Kita (heart), RS Pusat Otak Nasional (brain), RSAB Harapan Kita (mothers and babies), RSJ Dr. Soeharto Heerdjan and RSKD Duren Sawit (mental health) |

---

## The AI Model

The app uses a small language model that understands both Indonesian and English. It is based on *multilingual-e5-small*.

It learned from two sources:

* **Real emergency department visits** from a published Yale study, with each complaint written in both English and Indonesian.
* **300 short patient stories**, written in both languages. They teach the model the difference between a mild complaint and a serious one.

It was then tested on cases it had never seen:

* emergency triage cases from a Korean hospital study,
* everyday symptom descriptions,
* written patient scenarios.

The model is published on Hugging Face: [maestic/triage-e5-small-bilingual](https://huggingface.co/maestic/triage-e5-small-bilingual).

---

## Requirements

* **Computer:**
  * Windows, macOS or Linux.
  * At least 2 GB of free memory (RAM). The app uses about 1 GB while it runs.
  * About 2 GB of free disk space for the libraries and the AI model.
  * No graphics card (GPU) is needed.
* **[Python 3.13](https://www.python.org/downloads/).**
* **Internet connection:**
  * to download the AI model the first time,
  * for the map, routes and address search.
* **A modern browser** such as Chrome, Edge or Firefox. Sharing the device location works on `http://localhost` or on an `https://` address.
* **Python packages**, listed in `requirements.txt` and installed in the next step:

  | Package | Used for |
  |---|---|
  | `streamlit` | the web app |
  | `transformers`, `torch` | running the AI model |
  | `folium`, `streamlit-folium` | the map |

---

## Installation

**1. Download the project**

```bash
git clone https://github.com/Maesticc/optimization-healthcare-ai.git
cd optimization-healthcare-ai
```

**2. (Optional) Create a virtual environment**, so the packages stay separate from the rest of your computer:

```bash
python -m venv venv
venv\Scripts\activate         # Windows
source venv/bin/activate      # macOS / Linux
```

**3. Install the packages**

```bash
pip install -r requirements.txt
```

**4. Start the app**

```bash
streamlit run st.py
```

* The app opens in your browser. If it does not, go to `http://localhost:8501`.
* The first start downloads the AI model (about 490 MB) from Hugging Face, which can take a few minutes. Later starts are much faster.
* To stop the app, press `Ctrl + C` in the terminal.

---

## How to Use

**1. Allow location access**

When the app opens, the browser asks whether to share your location.

* **Allow:** the patient starts at your location.
* **Block:** the patient starts at Monas, central Jakarta.

You can change the location later in either case.

**2. Describe the patient**

* **Patient name or alias** is optional. Use a made-up name, never a real one.
* **Describe symptoms** in your own words, in Indonesian or English. For example:
  * *dada saya sakit dan keringat dingin*
  * *batuk ringan sudah dua hari*
  * *my father suddenly cannot move his left arm*
* Click **🔍 Assess Patient**.

**3. Read the result**

* **Final risk level:** the urgency used for the dispatch. Next to it are the AI's own rating and how confident it was.
* **A yellow box** means the safety rules raised the urgency, and it says why.
* **Recommended hospital:** if it is a specialist hospital, a note explains why it was chosen and how long the drive is.
* **Nearest emergency departments:** the 3 closest hospitals for first treatment, with their driving time.

**4. Check the patient's location**

* To move the patient, type an address (for example *Jl. Jend. Sudirman No. 1*) and click **🔍 Search**. If the wrong place was found, pick another one under **Not the right place?**.
* You can also click the map to put the patient exactly where they are.
* **📍 Use this device's location** brings the patient back to your location.
* The recommended hospital and the route update automatically.
* The travel time under the map assumes no traffic. Click **🗺️ Open this route in Google Maps** to see live traffic.

**5. Let a clinician confirm, if asked**

* If a red **Clinician review required** box appears, a clinician chooses the confirmed risk level and clicks **✅ Confirm Risk Level**.
* A clinician can also change the urgency at any time under **🧑‍⚕️ Clinician override**. Lowering it requires a reason.

**6. Dispatch the patient**

1. Optionally enter the **Operator name**.
2. Tick **I have reviewed this assessment and confirm the dispatch**.
3. Click **🚑 Dispatch Patient**.

The next screen shows the hospital and the route. Then:

* **➕ New Patient** starts the next case.
* **↩️ Reassess** starts over without dispatching.

**7. Follow the hospitals and the log**

At the bottom of the page:

* **🏨 Hospital Capacity Status** shows the beds used in each hospital. **🔄 Reset simulation** empties them again.
* **📝 Session log** lists every assessment, decision and dispatch.

---

## Built With

* [Streamlit](https://streamlit.io/) for the web app
* [Hugging Face Transformers](https://huggingface.co/docs/transformers) and [PyTorch](https://pytorch.org/) for the AI model
* [Folium](https://python-visualization.github.io/folium/) for the map
* [OpenStreetMap](https://www.openstreetmap.org/) for map data, [OSRM](https://project-osrm.org/) for routes and [Nominatim](https://nominatim.org/) for address search

---

## Data and Credits

* **Training data:** Hong WS, Haimovich AD, Taylor RA (2018). *Predicting hospital admission at emergency department triage using machine learning.* PLOS ONE 13(7): e0201016. [doi:10.1371/journal.pone.0201016](https://doi.org/10.1371/journal.pone.0201016). The data itself is not included in this repository.
* **Test cases (KTAS):** Moon SH, Shim JL, Park KS, Park CS (2019). *Triage accuracy and causes of mistriage using the Korean Triage and Acuity Scale.* PLOS ONE 14(9): e0216972. [doi:10.1371/journal.pone.0216972](https://doi.org/10.1371/journal.pone.0216972). CC BY 4.0. The complaints were translated into English and Indonesian.
* **Test cases (everyday symptoms):** [Symptom2Disease](https://www.kaggle.com/datasets/niyarrbarman/symptom2disease) by Niyar R Barman, CC0.
* **Map data and hospital locations:** © OpenStreetMap contributors (ODbL). The location of RS Jantung Harapan Kita comes from Wikipedia.
* **Hospital classes:** Pergub DKI Jakarta 114/2021 and the Ministry of Health.
