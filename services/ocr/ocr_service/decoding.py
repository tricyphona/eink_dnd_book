"""Greedy CTC decoding in numpy, independent of the Keras backend.

The model's final Dense layer outputs vocab_size + 2 classes: the characters,
plus two extra indices — [UNK] and the CTC blank (the last class).
"""

from __future__ import annotations

import numpy as np

DEFAULT_VOCABULARY = ["+", "-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
DEFAULT_BLANK_INDEX = 13


def _as_probs(row: np.ndarray) -> np.ndarray:
    """Return probabilities; apply softmax if the row looks like logits.

    Argmax is unaffected by softmax, so this only matters for the confidence
    value. A row that already sums to ~1 is treated as probabilities.
    """
    row = np.asarray(row, dtype=np.float64)
    if np.allclose(row.sum(axis=-1), 1.0, atol=1e-3):
        return row
    shifted = row - row.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def greedy_decode(
    probs: np.ndarray,
    vocabulary: list[str],
    blank_index: int,
) -> tuple[str, float]:
    """Decode one prediction row of shape (timesteps, classes).

    Accepts probabilities or logits (softmax is applied for the confidence
    value when the rows do not sum to 1). Collapses consecutive duplicate
    indices, drops the blank, and maps the remaining indices through the
    vocabulary (out-of-vocabulary indices are skipped). Returns
    (text, mean max-probability confidence).
    """
    probs = _as_probs(probs)
    indices = probs.argmax(axis=-1)
    confidence = float(probs.max(axis=-1).mean())
    chars: list[str] = []
    previous = -1
    for raw in indices:
        idx = int(raw)
        if idx != previous and idx != blank_index and 0 <= idx < len(vocabulary):
            chars.append(vocabulary[idx])
        previous = idx
    return "".join(chars), confidence
