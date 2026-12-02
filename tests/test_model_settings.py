"""Per-model settings file. No PyTorch needed."""

import json

import pytest

from helpers import MODEL_DIR
from triage import model_settings
from triage.safety import HIGH_ALERT_THRESHOLD


def test_default_threshold_without_a_settings_file(tmp_path):
    assert model_settings.high_alert_threshold(tmp_path) == HIGH_ALERT_THRESHOLD


def test_the_original_model_keeps_the_default():
    assert model_settings.high_alert_threshold(MODEL_DIR) == HIGH_ALERT_THRESHOLD


def test_tuned_threshold_is_read_from_the_model_folder(tmp_path):
    model_settings.write_settings(tmp_path, {"high_alert_threshold": 0.31})
    assert model_settings.high_alert_threshold(tmp_path) == 0.31


def test_writing_keeps_the_other_settings(tmp_path):
    model_settings.write_settings(tmp_path, {"tuned_on": "ktas-dev"})
    model_settings.write_settings(tmp_path, {"high_alert_threshold": 0.4})
    assert model_settings.read_settings(tmp_path) == {
        "tuned_on": "ktas-dev", "high_alert_threshold": 0.4,
    }


@pytest.mark.parametrize("value", [0, -0.1, 1.5, "0.3", True, None])
def test_an_invalid_threshold_is_refused(tmp_path, value):
    path = tmp_path / model_settings.SETTINGS_FILE
    path.write_text(json.dumps({"high_alert_threshold": value}), encoding="utf-8")
    with pytest.raises(ValueError):
        model_settings.high_alert_threshold(tmp_path)
