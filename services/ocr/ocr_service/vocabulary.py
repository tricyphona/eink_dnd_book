"""Vocabulary and label encoding for the OCR service and trainer.

Replaces the original project's TF-only StringLookup with plain numpy, so both
training and inference run on any Keras backend. Class layout (shared by trainer
and service):

    indices 0 .. V-1   characters (sorted, derived from the training labels)
    index  V           [UNK] / padding mask slot
    index  V+1         CTC blank (always the last class)

This matches the layout of the original project's models (V=12 -> 14 classes,
blank=13), so existing .keras checkpoints remain compatible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg"}


def parse_label(path: str | Path) -> str | None:
    """Extract the label from an img_<label>_<index>.<ext> filename.

    Labels may be multi-character (e.g. img_-10_3.bmp -> '-10'). Returns None for
    files that do not follow the convention.
    """
    stem = Path(path).stem
    if not stem.startswith("img_"):
        return None
    rest = stem[len("img_") :]
    if "_" not in rest:
        return None
    label = rest.rsplit("_", 1)[0]
    return label or None


def build_vocabulary(labels: list[str]) -> list[str]:
    """Sorted set of characters appearing in the labels (same as the original)."""
    return sorted({char for label in labels for char in label})


@dataclass(frozen=True)
class LabelEncoder:
    vocabulary: list[str]
    max_len: int

    @property
    def unk_index(self) -> int:
        return len(self.vocabulary)

    @property
    def blank_index(self) -> int:
        return len(self.vocabulary) + 1

    @property
    def pad_index(self) -> int:
        # The [UNK] slot doubles as the padding mask index for ctc_loss.
        return len(self.vocabulary)

    @property
    def num_classes(self) -> int:
        return len(self.vocabulary) + 2

    def encode(self, labels: list[str]) -> tuple[list[list[int]], list[int]]:
        """Encode labels to index lists plus their true lengths."""
        index_of = {char: i for i, char in enumerate(self.vocabulary)}
        encoded = []
        lengths = []
        for label in labels:
            if len(label) > self.max_len:
                raise ValueError(f"label {label!r} exceeds max_len {self.max_len}")
            ids = [index_of.get(char, self.unk_index) for char in label]
            encoded.append(ids)
            lengths.append(len(ids))
        return encoded, lengths

    def pad(self, encoded: list[list[int]]) -> np.ndarray:
        out = np.full((len(encoded), self.max_len), self.pad_index, dtype=np.int32)
        for row, ids in enumerate(encoded):
            out[row, : len(ids)] = ids
        return out

    def decode(self, indices) -> str:
        """Map model indices back to text, skipping blank/UNK/pad slots."""
        chars = []
        for raw in indices:
            idx = int(raw)
            if 0 <= idx < len(self.vocabulary):
                chars.append(self.vocabulary[idx])
        return "".join(chars)

    def to_dict(self) -> dict:
        return {
            "vocabulary": list(self.vocabulary),
            "max_len": self.max_len,
            "unk_index": self.unk_index,
            "blank_index": self.blank_index,
            "pad_index": self.pad_index,
            "num_classes": self.num_classes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LabelEncoder:
        return cls(vocabulary=list(data["vocabulary"]), max_len=int(data["max_len"]))


def save_vocabulary(encoder: LabelEncoder, path: str | Path) -> None:
    Path(path).write_text(json.dumps(encoder.to_dict(), indent=2), encoding="utf-8")


def load_vocabulary(path: str | Path) -> LabelEncoder:
    return LabelEncoder.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
