"""Backend-independent OCR ports.

No TensorFlow, Keras, or YOLO dependency is imposed on the core. A concrete
recognizer (for example one wrapping the existing Keras model) implements
the Recognizer port; YOLO requires separate evaluation and training before
it can back this interface. Inference runs after capture, never in the
input-reading loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from eink_dnd_book.touch.geometry import Stroke


class UnavailableBackendError(RuntimeError):
    """Raised when no OCR backend is installed or configured."""


@dataclass(frozen=True)
class RecognitionResult:
    """The outcome of recognizing one captured input."""

    text: str
    confidence: float


class Recognizer(Protocol):
    """Recognizes handwriting from collected strokes."""

    def recognize(self, strokes: Sequence[Stroke]) -> RecognitionResult:
        """Recognize the strokes and return the result."""
        ...


class UnavailableRecognizer:
    """Recognizer used when no backend is configured; always raises."""

    def recognize(self, strokes: Sequence[Stroke]) -> RecognitionResult:
        """Raise UnavailableBackendError."""
        raise UnavailableBackendError("no OCR backend is installed or configured")
