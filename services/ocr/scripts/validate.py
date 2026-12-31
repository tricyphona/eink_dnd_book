"""Accuracy report for an OCR model over a labeled samples directory.

Filenames are expected as img_<label>_<index>.<ext> (the label may be
multi-character, e.g. img_-10_0.bmp for '-10').

Usage (from services/ocr):
    python scripts/validate.py --samples-dir <dir with img_<label>_<index>.bmp files>
    python scripts/validate.py --samples-dir ... --model-path <bundle-or-keras>
    python scripts/validate.py --samples-dir ... --sweep    # legacy vocab/blank variants
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # services/ocr

from ocr_service.bundle import load_bundle
from ocr_service.decoding import DEFAULT_VOCABULARY
from ocr_service.recognizer import recognize_with_model
from ocr_service.vocabulary import IMAGE_SUFFIXES, parse_label
from PIL import Image

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts" / "ocr" / "detect_numbers_prediction.keras"
)

# char_to_num.json from the original project (an older training run without '+').
JSON_ORDER_VOCABULARY = ["-", "6", "7", "2", "1", "9", "0", "3", "5", "8", "4"]

VOCABULARY_VARIANTS = {
    "code-order": DEFAULT_VOCABULARY,
    "json-order": JSON_ORDER_VOCABULARY,
}


def evaluate(model, samples_dir: Path, vocabulary: list[str], blank_index: int):
    correct = 0
    mistakes = []
    files = sorted(p for p in samples_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    for path in files:
        label = parse_label(path)
        if not label or label == "unknown":
            continue
        with Image.open(path) as image:
            result = recognize_with_model(model, image, vocabulary, blank_index)
        if result.text == label:
            correct += 1
        else:
            mistakes.append((path.name, label, result.text))
    return correct, len(files), mistakes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=os.environ.get("OCR_MODEL_PATH", str(DEFAULT_MODEL_PATH)),
        help="bundle directory or legacy .keras file",
    )
    parser.add_argument("--samples-dir", default=os.environ.get("OCR_SAMPLES_DIR"))
    parser.add_argument("--backend", default=os.environ.get("KERAS_BACKEND", "jax"))
    parser.add_argument(
        "--sweep", action="store_true", help="try legacy vocabulary/blank-index variants"
    )
    args = parser.parse_args()

    if not args.samples_dir:
        parser.error("--samples-dir (or OCR_SAMPLES_DIR) is required")
    samples_dir = Path(args.samples_dir)
    bundle = load_bundle(args.model_path, backend=args.backend)

    if args.sweep:
        combos = [
            (name, vocab, blank)
            for name, vocab in VOCABULARY_VARIANTS.items()
            for blank in (11, 12, 13)
        ]
    else:
        combos = [("bundle", list(bundle.vocabulary), bundle.blank_index)]

    for name, vocabulary, blank_index in combos:
        correct, total, mistakes = evaluate(bundle.model, samples_dir, vocabulary, blank_index)
        accuracy = correct / total if total else 0.0
        print(
            f"vocab={name:10s} blank={blank_index:2d}  accuracy={correct}/{total} ({accuracy:.1%})"
        )
        for filename, label, predicted in mistakes[:10]:
            print(f"   {filename}: expected {label!r}, got {predicted!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
