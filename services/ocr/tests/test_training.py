"""Smoke tests for the trainer: tiny synthetic dataset, real Keras/JAX training.

KERAS_BACKEND must be set before ocr_service.training is imported (it imports
keras at module level for the CTCLayer definition).
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np
import pytest
from ocr_service.bundle import load_bundle
from ocr_service.decoding import greedy_decode
from ocr_service.training import (
    build_models,
    edit_distance,
    evaluate,
    load_samples,
    preprocess_samples,
    train,
)
from ocr_service.vocabulary import LabelEncoder
from PIL import Image, ImageDraw


def _make_dataset(directory, labels: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for i, label in enumerate(labels):
        image = Image.new("L", (64, 64), 255)
        ImageDraw.Draw(image).text((16, 16), label, fill=0)
        image.save(directory / f"img_{label}_{i}.png")


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ocr_train")
    train_dir = root / "train"
    labels = ["0", "1", "2", "3"] * 4  # 16 samples
    _make_dataset(train_dir, labels)
    samples, skipped = load_samples([train_dir])
    assert skipped == 0
    assert len(samples) == 16
    return root, samples


def test_load_samples_skips_unknown(tmp_path) -> None:
    _make_dataset(tmp_path, ["5"])
    (tmp_path / "img_unknown_123.png").write_bytes(b"")
    samples, skipped = load_samples([tmp_path])
    assert [s.label for s in samples] == ["5"]
    assert skipped == 1


def test_edit_distance() -> None:
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("abc", "ab") == 1
    assert edit_distance("abc", "xbc") == 1
    assert edit_distance("", "ab") == 2


def test_build_models_class_layout() -> None:
    _, prediction_model = build_models(vocab_size=4, lstm_units=(8, 4))
    # 4 chars + UNK + blank = 6 classes; blank is the last index.
    assert prediction_model.output_shape[-1] == 6


def test_train_smoke_and_bundle_roundtrip(dataset, tmp_path) -> None:
    root, samples = dataset
    out_dir = tmp_path / "bundle"

    report = train(
        samples,
        out_dir=out_dir,
        val_samples=samples[:4],
        epochs=2,
        batch_size=8,
        lstm_units=(8, 4),
        seed=1,
    )

    assert report["vocabulary"] == ["0", "1", "2", "3"]
    assert len(report["loss_history"]) == 2
    losses = report["loss_history"]
    assert losses[-1] < losses[0], f"loss did not decrease: {losses}"
    assert report["validation"]["count"] == 4

    # Bundle loads back with the same vocabulary and blank layout.
    bundle = load_bundle(out_dir)
    assert bundle.format == "bundle"
    assert bundle.vocabulary == ["0", "1", "2", "3"]
    assert bundle.blank_index == len(bundle.vocabulary) + 1

    # The reloaded model predicts and decodes end to end.
    images = preprocess_samples(samples[:2])
    logits = np.asarray(bundle.model.predict(images, verbose=0))
    assert logits.shape[0] == 2
    assert logits.shape[-1] == len(bundle.vocabulary) + 2
    text, confidence = greedy_decode(logits[0], bundle.vocabulary, bundle.blank_index)
    assert isinstance(text, str)
    assert 0.0 <= confidence <= 1.0


def test_evaluate_reports_mistakes(dataset) -> None:
    _, samples = dataset
    _, prediction_model = build_models(vocab_size=4, lstm_units=(8, 4))
    encoder = LabelEncoder(vocabulary=["0", "1", "2", "3"], max_len=1)
    result = evaluate(prediction_model, encoder, samples[:4])
    assert result["count"] == 4
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["mean_edit_distance"] >= 0.0
