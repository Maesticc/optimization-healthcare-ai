import pytest

from helpers import MODEL_DIR


@pytest.fixture(scope="session")
def triage_model():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from triage.model import TriageModel

    return TriageModel(MODEL_DIR)
