"""Helpers for driving st.py with Streamlit's AppTest."""

from streamlit.testing.v1 import AppTest

from helpers import ROOT

APP = str(ROOT / "st.py")


def start(timeout=180):
    at = AppTest.from_file(APP, default_timeout=timeout)
    at.run()
    assert not at.exception, at.exception
    return at


def button(at, label_part):
    for b in at.button:
        if label_part in b.label:
            return b
    raise AssertionError(f"No button containing {label_part!r}")


def click(at, label_part):
    button(at, label_part).click().run()
    assert not at.exception, at.exception
    return at


def texts(at):
    blocks = [
        *at.error, *at.warning, *at.success, *at.info, *at.markdown, *at.caption,
    ]
    return "\n".join(str(b.value) for b in blocks)


def assess(at, symptoms, name=""):
    at.text_input[0].input(name)
    at.text_area[0].input(symptoms)
    return click(at, "Assess Patient")


def acknowledge(at):
    at.checkbox(key="dispatch_ack").check().run()
    assert not at.exception, at.exception
    return at


def log_text(at):
    return "\n".join(
        f"{e['event']}: {e['detail']}" for e in at.session_state["log"]
    )
