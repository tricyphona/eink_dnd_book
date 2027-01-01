"""End-to-end test with the real model.

Skipped unless the weights file and a labeled samples directory are available:
set OCR_MODEL_PATH and OCR_SAMPLES_DIR (filenames img_<label>_<index>.bmp).
"""

import os
from pathlib import Path

import pytest
from ocr_service.recognizer import KerasRecognizer
from PIL import Image

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts" / "ocr" / "detect_numbers_prediction.keras"
)
MODEL_PATH = Path(os.environ.get("OCR_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
SAMPLES_DIR = os.environ.get("OCR_SAMPLES_DIR")

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() or not SAMPLES_DIR,
    reason="set OCR_MODEL_PATH and OCR_SAMPLES_DIR to run against the real model",
)


def test_real_model_recognizes_labeled_samples() -> None:
    samples = sorted(Path(SAMPLES_DIR).glob("*.bmp"))
    assert samples, "no samples found"
    recognizer = KerasRecognizer(MODEL_PATH)
    correct = 0
    for sample in samples[:20]:
        label = sample.stem[len("img_") :].rsplit("_", 1)[0]
        with Image.open(sample) as image:
            result = recognizer.recognize(image)
        if result.text == label:
            correct += 1
    assert correct >= 15, f"only {correct}/20 correct; run scripts/validate.py for a full report"
