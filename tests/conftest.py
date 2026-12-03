import os

import pytest

from triage.model_settings import APP_MODEL, APP_MODEL_REVISION

# Tests never call the public route server; routes are straight-line estimates.
os.environ["TRIAGE_ROUTING"] = "offline"


@pytest.fixture(scope="session")
def app_model_dir():
    """The app's model, downloaded once from Hugging Face; skips when offline."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from triage.model import resolve_model_dir

    try:
        return resolve_model_dir(APP_MODEL, APP_MODEL_REVISION)
    except Exception as error:  # no network, Hugging Face down, ...
        pytest.skip(f"the app's model could not be downloaded: {error}")


@pytest.fixture(scope="session")
def triage_model(app_model_dir):
    from triage.model import TriageModel

    return TriageModel(app_model_dir)
