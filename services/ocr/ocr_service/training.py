"""Model building, training, and evaluation for the OCR service.

Ported from eik_character_sheet/ocr/training.py to Keras 3 + JAX (no TensorFlow).
Deliberate fixes versus the original:

- StringLookup (TF-only) is replaced by vocabulary.LabelEncoder (numpy).
- ctc_loss is fed TRUE label lengths; the original passed the padded label width.
- dense2 outputs logits; the original fed softmax outputs into a loss that applies
  log_softmax internally. Argmax decoding is unaffected.
- Hardcoded paths and the nonsense radon import are gone; data comes from CLI args.

NOTE: set KERAS_BACKEND before importing this module (it imports keras at module
level for the CTCLayer definition). scripts/train.py does this for you.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ocr_service.preprocessing import preprocess_segment
from ocr_service.vocabulary import (
    IMAGE_SUFFIXES,
    LabelEncoder,
    build_vocabulary,
    parse_label,
)

IMAGE_WIDTH = 48
IMAGE_HEIGHT = 64


import keras  # noqa: E402  (backend must be selected via env before this import)
from keras import layers, ops  # noqa: E402


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str


def load_samples(dirs: list[str | Path]) -> tuple[list[Sample], int]:
    """Load img_<label>_<index>.<ext> samples from one or more directories.

    Returns (samples, skipped) where skipped counts files with no usable label
    (including 'unknown' placeholders from the service's collect mode).
    """
    samples: list[Sample] = []
    skipped = 0
    for directory in dirs:
        directory = Path(directory)
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
                continue
            label = parse_label(path)
            if not label or label == "unknown":
                skipped += 1
                continue
            samples.append(Sample(path=path, label=label))
    return samples, skipped


class CTCLayer(keras.layers.Layer):
    """Adds CTC loss from [label, label_length, logits] inputs."""

    def __init__(self, pad_index: int, **kwargs):
        super().__init__(**kwargs)
        self.pad_index = int(pad_index)

    def call(self, inputs):
        label, label_length, y_pred = inputs
        batch = ops.shape(y_pred)[0]
        input_length = ops.cast(ops.shape(y_pred)[1], "int32") * ops.ones((batch,), dtype="int32")
        lengths = ops.reshape(ops.cast(label_length, "int32"), (-1,))
        loss = keras.ops.nn.ctc_loss(
            label, y_pred, lengths, input_length, mask_index=self.pad_index
        )
        self.add_loss(loss)
        return y_pred

    def get_config(self):
        return {**super().get_config(), "pad_index": self.pad_index}


def build_models(
    vocab_size: int,
    image_width: int = IMAGE_WIDTH,
    image_height: int = IMAGE_HEIGHT,
    lstm_units: tuple[int, int] = (128, 64),
    pad_index: int | None = None,
):
    """Build (train_model, prediction_model), ported from the original build_model().

    Class layout: 0..V-1 characters, V = [UNK]/pad, V+1 = CTC blank (last class).
    dense2 outputs logits; ctc_loss applies log_softmax internally.
    """
    pad_index = vocab_size if pad_index is None else pad_index

    image = keras.Input(shape=(image_width, image_height, 1), name="image", dtype="float32")
    label = keras.Input(shape=(None,), name="label", dtype="int32")
    label_length = keras.Input(shape=(1,), name="label_length", dtype="int32")

    x = layers.Conv2D(
        32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same", name="Conv1"
    )(image)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Conv2D(
        64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same", name="Conv2"
    )(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Conv2D(
        64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same", name="Conv3"
    )(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)

    new_shape = (image_width // 8, (image_height // 8) * 64)
    x = layers.Reshape(target_shape=new_shape, name="reshape")(x)
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Bidirectional(
        layers.LSTM(lstm_units[0], return_sequences=True, dropout=0.25), name="bidirectional_2"
    )(x)
    x = layers.Bidirectional(
        layers.LSTM(lstm_units[1], return_sequences=True, dropout=0.25), name="bidirectional_3"
    )(x)
    logits = layers.Dense(vocab_size + 2, name="dense2")(x)

    output = CTCLayer(pad_index, name="ctc_loss")([label, label_length, logits])

    train_model = keras.Model(
        inputs=[image, label, label_length], outputs=output, name="handwriting_recognizer"
    )
    train_model.compile(optimizer=keras.optimizers.Adam())
    prediction_model = keras.Model(
        inputs=image, outputs=logits, name="handwriting_recognizer_inference"
    )
    return train_model, prediction_model


def preprocess_samples(samples: list[Sample]) -> np.ndarray:
    """Preprocess sample images to model inputs (no trim: labels cover the whole image)."""
    arrays = []
    for sample in samples:
        with Image.open(sample.path) as im:
            arrays.append(preprocess_segment(im))
    return np.stack(arrays)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between two strings."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ca != cb),
                )
            )
        previous = current
    return previous[-1]


def evaluate(prediction_model, encoder: LabelEncoder, samples: list[Sample]) -> dict:
    """Greedy-decode accuracy and mean edit distance over samples."""
    from ocr_service.decoding import greedy_decode

    if not samples:
        return {"count": 0, "accuracy": 0.0, "mean_edit_distance": 0.0, "mistakes": []}
    images = preprocess_samples(samples)
    probs = np.asarray(prediction_model.predict(images, verbose=0))
    correct = 0
    distances = []
    mistakes = []
    for row, sample in zip(probs, samples, strict=True):
        text, _ = greedy_decode(row, encoder.vocabulary, encoder.blank_index)
        dist = edit_distance(sample.label, text)
        distances.append(dist)
        if text == sample.label:
            correct += 1
        else:
            mistakes.append({"file": sample.path.name, "expected": sample.label, "got": text})
    return {
        "count": len(samples),
        "accuracy": correct / len(samples),
        "mean_edit_distance": float(np.mean(distances)),
        "mistakes": mistakes[:10],
    }


def train(
    train_samples: list[Sample],
    out_dir: str | Path,
    val_samples: list[Sample] | None = None,
    test_samples: list[Sample] | None = None,
    epochs: int = 50,
    batch_size: int = 64,
    lstm_units: tuple[int, int] = (128, 64),
    seed: int = 42,
) -> dict:
    """Train a model and export a bundle to out_dir. Returns a report dict."""
    if not train_samples:
        raise ValueError("no training samples")
    keras.utils.set_random_seed(seed)

    all_labels = [s.label for s in train_samples]
    all_labels.extend(s.label for s in (val_samples or []) + (test_samples or []))
    vocabulary = build_vocabulary([s.label for s in train_samples])
    max_len = max(len(label) for label in all_labels)
    encoder = LabelEncoder(vocabulary=vocabulary, max_len=max_len)

    unknown_val_chars = sorted(
        {c for s in (val_samples or []) + (test_samples or []) for c in s.label} - set(vocabulary)
    )

    train_images = preprocess_samples(train_samples)
    encoded, lengths = encoder.encode([s.label for s in train_samples])
    x_train = [
        train_images,
        encoder.pad(encoded),
        np.asarray(lengths, dtype=np.int32).reshape(-1, 1),
    ]

    train_model, prediction_model = build_models(
        vocab_size=len(vocabulary), lstm_units=lstm_units, pad_index=encoder.pad_index
    )

    fit_kwargs = {}
    if val_samples:
        val_images = preprocess_samples(val_samples)
        val_encoded, val_lengths = encoder.encode([s.label for s in val_samples])
        fit_kwargs["validation_data"] = (
            [
                val_images,
                encoder.pad(val_encoded),
                np.asarray(val_lengths, dtype=np.int32).reshape(-1, 1),
            ],
            None,
        )

    try:
        history = train_model.fit(
            x_train, y=None, epochs=epochs, batch_size=batch_size, verbose=2, **fit_kwargs
        )
    except (TypeError, ValueError):
        # Some Keras versions require an explicit y even when losses come from add_loss.
        history = train_model.fit(
            x_train,
            y=np.zeros((len(train_samples), 1), dtype=np.float32),
            epochs=epochs,
            batch_size=batch_size,
            verbose=2,
            **fit_kwargs,
        )

    report = {
        "vocabulary": vocabulary,
        "vocab_size": len(vocabulary),
        "max_label_length": max_len,
        "train_samples": len(train_samples),
        "unknown_val_chars": unknown_val_chars,
        "epochs": epochs,
        "loss_history": [float(v) for v in history.history.get("loss", [])],
        "validation": evaluate(prediction_model, encoder, val_samples or []),
        "test": evaluate(prediction_model, encoder, test_samples or []),
    }

    from ocr_service.bundle import save_bundle

    save_bundle(
        prediction_model,
        encoder,
        out_dir,
        extra={
            "epochs": epochs,
            "batch_size": batch_size,
            "lstm_units": list(lstm_units),
            "train_samples": len(train_samples),
            "final_loss": report["loss_history"][-1] if report["loss_history"] else None,
            "validation_accuracy": report["validation"]["accuracy"],
            "test_accuracy": report["test"]["accuracy"],
        },
    )
    report["out_dir"] = str(out_dir)
    return report
