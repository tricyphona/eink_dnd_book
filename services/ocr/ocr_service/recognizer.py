"""Recognizer implementations for the OCR service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from ocr_service.bundle import load_bundle
from ocr_service.decoding import DEFAULT_BLANK_INDEX, DEFAULT_VOCABULARY, greedy_decode
from ocr_service.preprocessing import EmptyImageError, preprocess_segment, trim


@dataclass(frozen=True)
class SegmentResult:
    index: int
    char: str
    confidence: float


@dataclass(frozen=True)
class Recognition:
    text: str
    segments: tuple[SegmentResult, ...]


class Recognizer(Protocol):
    def recognize(self, image: Image.Image) -> Recognition:
        """Recognize the characters in an image."""
        ...


def load_keras_model(model_path: str | Path, backend: str = "jax"):
    """Deserialize a legacy .keras model (compat wrapper around load_bundle).

    Prefer load_bundle() directly for new code; this exists so older callers
    keep working. Reads the .keras archive directly (config.json +
    model.weights.h5) so neither TensorFlow nor h5py is required.
    KERAS_BACKEND is set before importing keras.
    """
    bundle = load_bundle(model_path, backend=backend)
    return bundle.model


def recognize_with_model(
    model,
    image: Image.Image,
    vocabulary: list[str] = DEFAULT_VOCABULARY,
    blank_index: int = DEFAULT_BLANK_INDEX,
) -> Recognition:
    """Run the full pipeline on one image: trim, preprocess, predict, decode."""
    segments = trim(image)
    if not segments:
        raise EmptyImageError("no ink found in image")
    batch = np.stack([preprocess_segment(segment) for segment in segments])
    probs = np.asarray(model.predict(batch, verbose=0))
    results = []
    for index, row in enumerate(probs):
        text, confidence = greedy_decode(row, list(vocabulary), blank_index)
        results.append(SegmentResult(index=index, char=text, confidence=round(confidence, 4)))
    return Recognition(text="".join(s.char for s in results), segments=tuple(results))


class KerasRecognizer:
    """Recognizer backed by a Keras CTC model bundle or legacy .keras file.

    Accepts either a bundle directory (from scripts/train.py, carries its own
    vocabulary and blank index) or a legacy .keras file (vocabulary defaults to
    the original digits vocabulary unless overridden).
    """

    def __init__(
        self,
        model_path: str | Path,
        backend: str = "jax",
        vocabulary: list[str] | None = None,
        blank_index: int | None = None,
    ) -> None:
        bundle = load_bundle(model_path, backend=backend)
        self._model = bundle.model
        self._vocabulary = list(vocabulary) if vocabulary is not None else list(bundle.vocabulary)
        self._blank_index = blank_index if blank_index is not None else bundle.blank_index

    def recognize(self, image: Image.Image) -> Recognition:
        return recognize_with_model(self._model, image, self._vocabulary, self._blank_index)


class StubRecognizer:
    """Deterministic recognizer for API tests; no model required."""

    def __init__(self, text: str = "-12") -> None:
        self._text = text
        self.calls = 0

    def recognize(self, image: Image.Image) -> Recognition:
        self.calls += 1
        if not trim(image):
            raise EmptyImageError("no ink found in image")
        return Recognition(
            text=self._text,
            segments=tuple(
                SegmentResult(index=i, char=c, confidence=0.5) for i, c in enumerate(self._text)
            ),
        )
