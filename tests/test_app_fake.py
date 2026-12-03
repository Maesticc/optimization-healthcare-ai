"""UI flow tests with a fake model, so they run in CI without PyTorch or the
Git LFS weights. The app imports `triage.model` lazily inside load_model(),
so replacing it in sys.modules swaps the model for these tests only.
"""

import sys
import types

import pytest

st = pytest.importorskip("streamlit")
pytest.importorskip("streamlit.testing.v1")

from app_helpers import acknowledge, assess, button, click, log_text, start, texts  # noqa: E402
from triage.model_settings import APP_MODEL, APP_MODEL_REVISION  # noqa: E402
from triage.routing import Place  # noqa: E402
from triage.safety import HIGH, HIGH_ALERT_THRESHOLD, LOW, MEDIUM  # noqa: E402

# A red flag with no specialist hospital: goes to the nearest class 1.
GENERAL_EMERGENCY = "he collapsed and is unconscious"


def fake_probabilities(text):
    t = text.lower()
    if "fail" in t:
        raise RuntimeError("simulated inference failure")
    if "chest" in t or "dada" in t:
        # Mimics the real model's known miss on cardiac symptoms.
        return {MEDIUM: 1.0, HIGH: 0.0, LOW: 0.0}
    if "demam" in t:
        return {MEDIUM: 0.7, HIGH: 0.3, LOW: 0.0}
    return {LOW: 0.99, MEDIUM: 0.01, HIGH: 0.0}


def hospital(at, hospital_id):
    return next(h for h in at.session_state["hospitals"] if h.id == hospital_id)


def fill(h):
    h.current, h.ugd_current = h.capacity, h.ugd_capacity


def make_fake_model_module(fail_load, high_alert_threshold):
    module = types.ModuleType("triage.model")
    module.load_attempts = 0

    class TriageModel:
        def __init__(self, model_path, revision=None):
            module.load_attempts += 1
            module.loaded = (model_path, revision)
            if fail_load:
                raise OSError("simulated missing model weights")
            self.high_alert_threshold = high_alert_threshold

        def predict(self, text):
            return types.SimpleNamespace(
                probabilities=fake_probabilities(text), was_truncated=False
            )

    module.TriageModel = TriageModel
    module.MAX_TOKENS = 512
    return module


@pytest.fixture
def use_fake_model(monkeypatch):
    """Install the fake model. Call again with fail_load=True to break loading."""

    def install(fail_load=False, high_alert_threshold=HIGH_ALERT_THRESHOLD):
        monkeypatch.setitem(
            sys.modules,
            "triage.model",
            make_fake_model_module(fail_load, high_alert_threshold),
        )
        st.cache_resource.clear()

    install()
    yield install
    # Never leak the fake model into tests that use the real one.
    st.cache_resource.clear()


def test_red_flag_escalates_and_dispatch_needs_acknowledgement(use_fake_model):
    at = assess(start(), "chest pain since this morning", name="Budi")

    assert at.metric[0].value == "🔴 HIGH"       # final
    assert at.metric[1].value == "🟠 MEDIUM"     # what the model said
    assert "Escalated to HIGH_RISK" in texts(at)
    # Chest pain: the heart hospital, a few minutes farther than RSPAD.
    assert at.session_state["hospital_id"] == "jantung-harapan-kita"
    assert "Specialist hospital for heart and blood vessels (about 8 min)" in texts(at)
    assert "general hospital, RSPAD Gatot Soebroto, is about 3 min away" in texts(at)

    assert button(at, "Dispatch Patient").disabled  # not acknowledged yet
    acknowledge(at)
    at.text_input(key="operator_name").input("Perawat Sari").run()
    click(at, "Dispatch Patient")

    assert "successfully dispatched" in texts(at)
    assert hospital(at, "jantung-harapan-kita").ugd_current == 1
    assert "confirmed by Perawat Sari (self-reported" in log_text(at)


def test_caution_sign_blocks_dispatch_until_clinician_confirms(use_fake_model):
    at = assess(start(), "bapak susah napas dari tadi")

    assert at.metric[0].value == "🟢 LOW"
    assert "Clinician review required" in texts(at)
    assert "warning signs mentioned" in texts(at)
    assert button(at, "Dispatch Patient").disabled

    click(at, "Confirm Risk Level")
    assert at.session_state["risk_source"] == "clinician"
    acknowledge(at)
    assert not button(at, "Dispatch Patient").disabled


def test_the_app_loads_the_pinned_hugging_face_model(use_fake_model):
    start()
    assert sys.modules["triage.model"].loaded == (APP_MODEL, APP_MODEL_REVISION)


@pytest.mark.parametrize("threshold, expected", [(0.15, "🔴 HIGH"), (0.5, "🟠 MEDIUM")])
def test_the_alert_threshold_comes_from_the_model(use_fake_model, threshold, expected):
    # The fake model gives "demam" a 30% HIGH_RISK probability.
    use_fake_model(high_alert_threshold=threshold)
    at = assess(start(), "demam dan menggigil sejak kemarin")
    assert at.metric[0].value == expected


def test_lowering_the_risk_requires_a_reason(use_fake_model):
    at = assess(start(), "chest pain since this morning")
    assert at.session_state["risk"] == HIGH

    at.selectbox[0].select(LOW).run()
    click(at, "Apply Override")
    assert at.session_state["risk"] == HIGH  # refused without a reason
    assert "give a reason" in texts(at)

    at.text_input(key="override_reason").input("muscle strain after gym, ECG normal").run()
    click(at, "Apply Override")
    assert at.session_state["risk"] == LOW
    assert at.metric[1].value == "🟠 MEDIUM"  # original AI output is kept
    assert "reason: muscle strain" in log_text(at)


def test_raising_the_risk_needs_no_reason(use_fake_model):
    at = assess(start(), "batuk ringan sudah dua hari")
    at.selectbox[0].select(MEDIUM).run()
    click(at, "Apply Override")
    assert at.session_state["risk"] == MEDIUM
    assert at.session_state["risk_source"] == "clinician"


def test_inference_failure_falls_back_to_manual_triage(use_fake_model):
    at = assess(start(), "fail: batuk dan pilek")

    assert at.session_state["patient"] is not None  # patient still recorded
    assert "AI assessment failed" in texts(at)
    assert at.metric[0].value == "⚪ Not set"
    assert at.metric[1].value == "Unavailable"
    assert button(at, "Dispatch Patient").disabled

    at.selectbox[0].select(MEDIUM).run()
    click(at, "Confirm Risk Level")
    assert at.session_state["risk"] == MEDIUM
    acknowledge(at)
    click(at, "Dispatch Patient")
    assert "successfully dispatched" in texts(at)


def test_inference_failure_still_applies_red_flags(use_fake_model):
    at = assess(start(), "fail: pasien tidak bernapas")

    assert at.session_state["risk"] == HIGH
    assert at.session_state["risk_source"] == "safety rules"
    assert "Clinician review required" not in texts(at)


def test_app_runs_in_manual_mode_when_model_cannot_load(use_fake_model):
    use_fake_model(fail_load=True)
    at = start()
    assert "could not be loaded" in texts(at)

    assess(at, "pasien tidak sadarkan diri")
    assert at.session_state["risk"] == HIGH  # red flags work without the model

    click(at, "Reassess")
    assess(at, "batuk ringan sudah dua hari")
    assert at.session_state["risk"] is None
    assert "manual triage" in texts(at)


def test_empty_symptoms_show_a_warning(use_fake_model):
    at = click(start(), "Assess Patient")
    assert at.session_state["patient"] is None
    assert any("describe" in str(w.value) for w in at.warning)


def test_new_patient_starts_clean(use_fake_model):
    at = assess(start(), "chest pain since this morning")
    acknowledge(at)
    click(at, "Dispatch Patient")
    click(at, "New Patient")

    assert at.session_state["patient"] is None
    assert at.text_area[0].value == ""
    assert len(at.session_state["log"]) == 2  # assessed + dispatched


def test_dispatch_rechecks_capacity_and_updates_recommendation(use_fake_model):
    at = assess(start(), GENERAL_EMERGENCY)
    assert at.session_state["hospital_id"] == "rspad"  # nearest class 1 to Monas

    # Every class 1 hospital fills up between assessment and dispatch.
    for h in at.session_state["hospitals"]:
        if h.hospital_class == 1:
            fill(h)

    acknowledge(at)
    click(at, "Dispatch Patient")
    assert not at.session_state["dispatched"]
    assert "no longer available" in texts(at)
    assert hospital(at, at.session_state["hospital_id"]).hospital_class == 2
    assert "less capable than recommended" in texts(at)


def test_a_full_hospital_sends_the_patient_to_the_next_nearest(use_fake_model):
    at = assess(start(), GENERAL_EMERGENCY)
    fill(hospital(at, "rspad"))
    acknowledge(at)
    click(at, "Dispatch Patient")
    assert "no longer available" in texts(at)
    assert at.session_state["hospital_id"] == "tarakan"  # next nearest class 1


def test_changing_the_decision_clears_the_acknowledgement(use_fake_model):
    at = assess(start(), "batuk ringan sudah dua hari")
    acknowledge(at)
    assert not button(at, "Dispatch Patient").disabled

    at.selectbox[0].select(MEDIUM).run()
    click(at, "Apply Override")  # new risk level and a different hospital
    assert at.checkbox(key="dispatch_ack").value is False
    assert button(at, "Dispatch Patient").disabled


def test_new_decision_clears_a_stale_capacity_notice(use_fake_model):
    at = assess(start(), GENERAL_EMERGENCY)
    fill(hospital(at, "rspad"))
    acknowledge(at)
    click(at, "Dispatch Patient")
    assert "no longer available" in texts(at)

    at.selectbox[0].select(MEDIUM).run()
    at.text_input(key="override_reason").input("stable vitals, pain reproducible").run()
    click(at, "Apply Override")
    assert at.session_state["notice"] is None
    assert "no longer available" not in texts(at)


def test_failed_model_load_is_not_retried_on_every_click(use_fake_model):
    use_fake_model(fail_load=True)
    fake = sys.modules["triage.model"]
    at = start()
    at.text_input[0].input("Budi").run()
    at.text_area[0].input("batuk ringan").run()
    assert fake.load_attempts == 1  # failure is cached, not retried per click

    click(at, "Retry loading the AI model")
    assert fake.load_attempts == 2
    assert "could not be loaded" in texts(at)  # still failing, still manual mode


# --------------------------------------------------------------------------
# Specialist hospitals, nearest emergency departments, patient location
# --------------------------------------------------------------------------

CAKUNG = (-6.18, 106.95)  # east Jakarta, far from the heart hospital


def place_patient(at, point):
    at.session_state["location"] = point
    at.session_state["location_source"] = "map"
    return at


def test_a_full_heart_hospital_falls_back_to_a_general_one(use_fake_model):
    at = assess(start(), "chest pain since this morning")
    fill(hospital(at, "jantung-harapan-kita"))
    acknowledge(at)
    click(at, "Dispatch Patient")
    assert "no longer available" in texts(at)
    assert at.session_state["hospital_id"] == "rspad"
    assert "No specialist hospital for heart and blood vessels has a free bed" in texts(at)


def test_a_far_away_specialist_is_skipped(use_fake_model):
    at = assess(place_patient(start(), CAKUNG), "chest pain since this morning")
    assert at.session_state["hospital_id"] == "persahabatan"  # nearest class 1
    assert "so the nearer hospital was chosen" in texts(at)


def test_a_stroke_goes_to_the_brain_hospital(use_fake_model):
    stroke = "sudden weakness on the left side of the face and arm"
    at = assess(place_patient(start(), (-6.24, 106.86)), stroke)  # Cawang
    assert at.session_state["hospital_id"] == "pon"


def test_the_nearest_emergency_departments_are_listed(use_fake_model):
    at = assess(start(), "chest pain since this morning")
    listing = next(m.value for m in at.markdown if "Nearest emergency departments" in m.value)
    assert listing.count("\n- ") == 3
    assert "RSPAD Gatot Soebroto" in listing  # the closest one to Monas
    assert "Harapan Kita" not in listing      # specialist hospitals are left out


def test_the_nearest_list_marks_the_recommended_hospital(use_fake_model):
    at = assess(start(), GENERAL_EMERGENCY)
    listing = next(m.value for m in at.markdown if "Nearest emergency departments" in m.value)
    assert "RSPAD Gatot Soebroto (Class 1, kelas A): about 3 min ← recommended" in listing


def test_address_search_moves_the_patient(use_fake_model, monkeypatch):
    st.cache_data.clear()
    places = [Place("Jalan A, Jakarta", (-6.20, 106.80)), Place("Jalan B, Jakarta", (-6.29, 106.80))]
    monkeypatch.setattr("triage.routing.search_address", lambda query: places)
    at = assess(start(), GENERAL_EMERGENCY)

    at.text_input(key="address_query").input("jalan a")
    click(at, "Search")
    assert at.session_state["location"] == (-6.20, 106.80)
    assert "Address: Jalan A, Jakarta" in texts(at)

    at.selectbox(key="address_choice").select(1).run()
    assert at.session_state["location"] == (-6.29, 106.80)
    assert at.session_state["hospital_id"] == "fatmawati"  # recomputed for the new place


def test_address_search_reports_when_it_is_unavailable(use_fake_model):
    st.cache_data.clear()
    at = assess(start(), GENERAL_EMERGENCY)
    at.text_input(key="address_query").input("Jl. Sudirman")
    click(at, "Search")
    assert "address search is unavailable" in texts(at)
    assert at.session_state["location_source"] == "default"


def test_a_new_patient_starts_at_the_device_location(use_fake_model):
    at = start()
    assert "Default location (Monas)" in texts(at)
    at.session_state["device_location"] = (-6.25, 106.80)
    at.session_state["device_status"] = "found"
    at = assess(at, GENERAL_EMERGENCY)
    click(at, "Reassess")

    assert at.session_state["location"] == (-6.25, 106.80)
    assert "Using this device's location" in texts(at)
