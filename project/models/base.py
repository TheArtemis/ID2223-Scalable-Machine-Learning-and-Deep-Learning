"""Shared inference contract for intent classifiers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


class IntentClassifier(ABC):
    @abstractmethod
    def predict(self, text: str) -> Prediction:
        """Classify one query and return its intent and confidence."""
        raise NotImplementedError
