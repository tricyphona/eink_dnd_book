"""Tests for greedy CTC decoding."""

import numpy as np
import pytest
from ocr_service.decoding import greedy_decode

VOCAB = ["+", "-", "0", "1"]


def _probs(indices: list[int], classes: int = 6) -> np.ndarray:
    """One-hot-ish probability rows that sum to exactly 1.0."""
    probs = np.full((len(indices), classes), 0.01 / (classes - 1), dtype=np.float64)
    for t, idx in enumerate(indices):
        probs[t, :] = 0.01 / (classes - 1)
        probs[t, idx] = 0.99
    return probs


def _logits(indices: list[int], classes: int = 6) -> np.ndarray:
    """Logit rows (arbitrary scale, do not sum to 1)."""
    logits = np.full((len(indices), classes), -3.0, dtype=np.float64)
    for t, idx in enumerate(indices):
        logits[t, idx] = 3.0
    return logits


def test_maps_indices_to_chars() -> None:
    text, _ = greedy_decode(_probs([0, 2, 3]), VOCAB, blank_index=5)
    assert text == "+01"


def test_collapses_consecutive_repeats() -> None:
    text, _ = greedy_decode(_probs([2, 2, 2]), VOCAB, blank_index=5)
    assert text == "0"


def test_blank_separates_repeats() -> None:
    text, _ = greedy_decode(_probs([2, 5, 2]), VOCAB, blank_index=5)
    assert text == "00"


def test_skips_out_of_vocabulary_indices() -> None:
    text, _ = greedy_decode(_probs([2, 4, 3]), VOCAB, blank_index=5)
    assert text == "01"


def test_confidence_is_mean_max_probability() -> None:
    _, confidence = greedy_decode(_probs([0, 1]), VOCAB, blank_index=5)
    assert confidence == pytest.approx(0.99)


def test_accepts_logits_same_argmax() -> None:
    text_probs, _ = greedy_decode(_probs([2, 5, 3]), VOCAB, blank_index=5)
    text_logits, confidence = greedy_decode(_logits([2, 5, 3]), VOCAB, blank_index=5)
    assert text_logits == text_probs == "01"
    # softmax(3 vs -3 over 6 classes) is high but below 1
    assert 0.9 < confidence < 1.0


def test_logits_confidence_differs_from_probability_confidence() -> None:
    _, conf_probs = greedy_decode(_probs([0]), VOCAB, blank_index=5)
    _, conf_logits = greedy_decode(_logits([0]), VOCAB, blank_index=5)
    assert conf_probs == pytest.approx(0.99)
    assert conf_logits != pytest.approx(0.99)
