"""Wrapper around the fine-tuned transformer triage classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from triage.model_settings import high_alert_threshold
from triage.safety import RISK_LEVELS

# Maximum sequence length supported by the underlying BERT model.
MAX_TOKENS = 512


@dataclass(frozen=True)
class Prediction:
    probabilities: dict[str, float]
    was_truncated: bool


def resolve_model_dir(source: str | Path, revision: str | None = None) -> Path:
    """A local model folder: `source` itself, or a Hugging Face repo id
    downloaded once (at `revision`) into the local Hugging Face cache."""
    path = Path(source)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(source), revision=revision))


class TriageModel:
    def __init__(self, model_path: str | Path, revision: str | None = None):
        model_path = resolve_model_dir(model_path, revision)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()

        config = self.model.config
        self.labels = [config.id2label[i] for i in range(config.num_labels)]
        if set(self.labels) != set(RISK_LEVELS):
            raise ValueError(
                f"Model labels {self.labels} do not match the expected "
                f"risk levels {RISK_LEVELS}"
            )

        # Pass to triage.safety.assess: tuned for this model, or the default.
        self.high_alert_threshold = high_alert_threshold(model_path)

    def predict(self, text: str) -> Prediction:
        """Return the probability of every risk level for `text`.

        Text longer than MAX_TOKENS is truncated so inference cannot crash;
        `was_truncated` reports when that happened.
        """
        token_count = len(self.tokenizer(text, verbose=False)["input_ids"])
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_TOKENS,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).tolist()
        return Prediction(
            probabilities=dict(zip(self.labels, probs)),
            was_truncated=token_count > MAX_TOKENS,
        )
