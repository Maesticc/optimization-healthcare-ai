"""UI smoke tests against the REAL model (downloaded from Hugging Face).

The same flows are covered with a fake model in test_app_fake.py, which also
runs in CI. These tests make sure the real model is wired in correctly.
"""

import pytest

pytest.importorskip("streamlit.testing.v1")

from app_helpers import acknowledge, assess, button, click, start, texts  # noqa: E402
pytestmark = [pytest.mark.model, pytest.mark.usefixtures("app_model_dir")]


def test_chest_pain_is_escalated_and_dispatched_to_the_heart_hospital():
    at = assess(start(), "chest pain and shortness of breath", name="Budi")

    assert at.metric[0].value == "🔴 HIGH"      # final, whatever the model says
    assert "RS Jantung dan Pembuluh Darah Harapan Kita" in texts(at)

    acknowledge(at)
    click(at, "Dispatch Patient")
    assert "successfully dispatched" in texts(at)
    heart = next(h for h in at.session_state["hospitals"] if h.id == "jantung-harapan-kita")
    assert heart.ugd_current == 1


def test_an_unconscious_patient_goes_to_the_nearest_class_1():
    at = assess(start(), "he collapsed and is unconscious")
    assert at.metric[0].value == "🔴 HIGH"
    assert at.session_state["hospital_id"] == "rspad"  # nearest class 1 to Monas


def test_nonsense_input_blocks_dispatch_until_clinician_confirms():
    at = assess(start(), "banana")

    assert "Clinician review required" in texts(at)
    assert button(at, "Dispatch Patient").disabled

    click(at, "Confirm Risk Level")
    acknowledge(at)
    assert not button(at, "Dispatch Patient").disabled
    assert "decided by: **clinician**" in texts(at)


def test_clinician_can_override_a_confident_prediction():
    at = assess(start(), "batuk ringan sudah dua hari")
    assert at.metric[0].value == "🟢 LOW"

    at.selectbox[0].select("MEDIUM_RISK").run()
    click(at, "Apply Override")
    assert at.metric[0].value == "🟠 MEDIUM"
    assert at.metric[1].value == "🟢 LOW"  # original model output is kept
    assert at.session_state["risk_source"] == "clinician"
