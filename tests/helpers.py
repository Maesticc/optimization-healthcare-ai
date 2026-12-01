from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "finished_triage_model"


def model_available() -> bool:
    """True when the real model weights are present (not a Git LFS pointer)."""
    weights = MODEL_DIR / "model.safetensors"
    return weights.exists() and weights.stat().st_size > 1_000_000


requires_model = pytest.mark.skipif(
    not model_available(),
    reason="model weights not available (run `git lfs pull`)",
)
