"""Settings that belong to one trained model, stored in its folder.

The safety layer raises a case to HIGH_RISK when the model gives HIGH_RISK at
least a set probability. The default, `triage.safety.HIGH_ALERT_THRESHOLD`
(15%), suits the original IndoBERT model, which is almost always ~0% or ~100%
sure. A model that spreads its probabilities more needs a higher value, or it
raises many mild cases to HIGH. So a model folder can hold a
`triage_settings.json`, written by `python -m training.tune_threshold`:

    {"high_alert_threshold": 0.3, ...}

Without the file the default applies. Pure Python, so it is tested without
PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path

from triage.safety import HIGH_ALERT_THRESHOLD

SETTINGS_FILE = "triage_settings.json"

# The model the app uses: the retrained bilingual model on Hugging Face, pinned
# to one upload so a later upload cannot change the app unnoticed. Its folder
# carries its own triage_settings.json (HIGH alert threshold 0.21).
APP_MODEL = "maestic/triage-e5-small-bilingual"
APP_MODEL_REVISION = "3c437baf92eeb3a387833982f94acc8cf665f5d9"


def read_settings(model_dir: str | Path) -> dict:
    """The model's settings, or {} when it has none."""
    path = Path(model_dir) / SETTINGS_FILE
    if not path.is_file():
        return {}
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return settings


def high_alert_threshold(model_dir: str | Path) -> float:
    """The model's tuned HIGH alert threshold, or the default."""
    value = read_settings(model_dir).get("high_alert_threshold", HIGH_ALERT_THRESHOLD)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError(
            f"high_alert_threshold in {Path(model_dir) / SETTINGS_FILE} must be a number "
            f"above 0 and at most 1, not {value!r}"
        )
    return float(value)


def write_settings(model_dir: str | Path, updates: dict) -> Path:
    """Merge `updates` into the model's settings file and return its path."""
    path = Path(model_dir) / SETTINGS_FILE
    settings = {**read_settings(model_dir), **updates}
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return path
