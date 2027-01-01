"""Tests for the backend-independent OCR ports."""

from __future__ import annotations

import pytest

from eink_dnd_book.ocr.ports import (
    RecognitionResult,
    UnavailableBackendError,
    UnavailableRecognizer,
)
from eink_dnd_book.touch.geometry import Point, Stroke


def test_unavailable_backend_error() -> None:
    recognizer = UnavailableRecognizer()
    strokes = [Stroke(points=(Point(0, 0), Point(1, 1)))]

    with pytest.raises(UnavailableBackendError, match="no OCR backend"):
        recognizer.recognize(strokes)

    result = RecognitionResult(text="fireball", confidence=0.9)
    assert result.text == "fireball"
    assert result.confidence == 0.9
