"""Smoke tests that drive the Streamlit UI headlessly with AppTest."""

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

from helpers import ROOT, requires_model  # noqa: E402

pytestmark = [pytest.mark.model, requires_model]

APP = str(ROOT / "st.py")
TIMEOUT = 180  # first run loads the model


def start():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    return at


def click(at, label_part):
    for button in at.button:
        if label_part in button.label:
            button.click().run()
            assert not at.exception
            return at
    raise AssertionError(f"No button containing {label_part!r}")


def texts(at):
    blocks = [*at.error, *at.warning, *at.success, *at.info, *at.markdown, *at.caption]
    return "\n".join(str(b.value) for b in blocks)


def assess(at, symptoms, name=""):
    at.text_input[0].input(name)
    at.text_area[0].input(symptoms)
    return click(at, "Assess Patient")


def test_chest_pain_is_escalated_and_dispatched_to_class_1():
    at = assess(start(), "chest pain and shortness of breath", name="Budi")

    assert at.metric[0].value == "🔴 HIGH"      # final
    assert at.metric[1].value == "🟠 MEDIUM"    # what the model said
    assert "Escalated to HIGH_RISK" in texts(at)
    assert "RSUP Cipto Mangunkusumo" in texts(at)

    click(at, "Dispatch Patient")
    assert "successfully dispatched" in texts(at)
    hospitals = at.session_state["hospitals"]
    assert hospitals[0].ugd_current == 1


def test_nonsense_input_blocks_dispatch_until_clinician_confirms():
    at = assess(start(), "banana")

    assert "Clinician review required" in texts(at)
    dispatch = next(b for b in at.button if "Dispatch" in b.label)
    assert dispatch.disabled

    click(at, "Confirm Risk Level")
    dispatch = next(b for b in at.button if "Dispatch" in b.label)
    assert not dispatch.disabled
    assert "decided by: **clinician**" in texts(at)


def test_clinician_can_override_a_confident_prediction():
    at = assess(start(), "batuk ringan sudah dua hari")
    assert at.metric[0].value == "🟢 LOW"

    at.selectbox[0].select("MEDIUM_RISK").run()
    click(at, "Apply Override")
    assert at.metric[0].value == "🟠 MEDIUM"
    assert at.metric[1].value == "🟢 LOW"  # original model output is kept
    assert at.session_state["risk_source"] == "clinician"


def test_empty_symptoms_show_a_warning():
    at = click(start(), "Assess Patient")
    assert at.session_state["patient"] is None
    assert any("describe" in str(w.value) for w in at.warning)
