"""Fine-tuned DistilBERT for intent classification."""

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .base import IntentClassifier, Prediction

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "distilbert"
MAX_LENGTH = 64


class DistilBertClassifier(IntentClassifier):
    def __init__(self, artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR) -> None:
        artifact_dir = Path(artifact_dir)
        if not artifact_dir.is_dir():
            raise FileNotFoundError(f"Run the fine-tuning notebook to create DistilBERT artifacts at {artifact_dir}.")

        self.tokenizer = AutoTokenizer.from_pretrained(artifact_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            artifact_dir, local_files_only=True
        ).cpu().eval()

    @torch.inference_mode()
    def predict(self, text: str) -> Prediction:
        inputs = self.tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        probabilities = self.model(**inputs).logits[0].softmax(dim=-1)
        top_class = probabilities.max(dim=-1)
        return Prediction(
            label=self.model.config.id2label[top_class.indices.item()],
            confidence=top_class.values.item(),
        )
