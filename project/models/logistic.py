"""TF-IDF logistic regression for intent classification."""

from pathlib import Path

import joblib

from .base import IntentClassifier, Prediction

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "logistic"
MODEL_FILENAME = "model.joblib"


class LogisticRegressionClassifier(IntentClassifier):
    def __init__(self, artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR) -> None:
        model_path = Path(artifact_dir) / MODEL_FILENAME
        if not model_path.is_file():
            raise FileNotFoundError(f"Run project/notebooks/logistic.ipynb to create {model_path}.")

        self.model = joblib.load(model_path)

    def predict(self, text: str) -> Prediction:
        probabilities = self.model.predict_proba([text])[0]
        # Match the highest probability to its intent label.
        top_class = probabilities.argmax()
        return Prediction(
            label=str(self.model.classes_[top_class]),
            confidence=float(probabilities[top_class]),
        )
