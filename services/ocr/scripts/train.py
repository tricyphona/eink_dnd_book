"""Train an OCR model and export a bundle the service can load.

Usage (from services/ocr):

    python scripts/train.py --data C:/projects/eink_character_sheet/ocr/single_number_train_data \
        --val-data C:/projects/eink_character_sheet/ocr/single_number_eval_data \
        --test-data C:/projects/eink_character_sheet/ocr/single_number_test_data \
        --out-dir ../../artifacts/ocr/runs/myrun --epochs 50

Data directories contain img_<label>_<index>.<ext> files (the service's collect
mode writes files in exactly this format). The vocabulary is derived from the
training labels, so retraining with letters later needs no code changes.

NOTE: KERAS_BACKEND is set from --backend before importing the training module.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # services/ocr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="training data dirs")
    parser.add_argument("--val-data", nargs="*", default=None, help="validation data dirs")
    parser.add_argument("--test-data", nargs="*", default=None, help="test data dirs")
    parser.add_argument("--out-dir", required=True, help="bundle output directory")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--backend", default=os.environ.get("KERAS_BACKEND", "jax"))
    parser.add_argument("--lstm-units", type=int, nargs=2, default=[128, 64])
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="cap training samples (quick smoke runs)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["KERAS_BACKEND"] = args.backend  # must precede the training import

    from ocr_service.training import load_samples, train

    train_samples, skipped = load_samples(args.data)
    if args.max_train_samples and len(train_samples) > args.max_train_samples:
        # Random subset, not the first N sorted files (alphabetical order
        # would bias the vocabulary toward early characters).
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(train_samples), size=args.max_train_samples, replace=False)
        train_samples = [train_samples[i] for i in sorted(indices)]
    val_samples, val_skipped = load_samples(args.val_data) if args.val_data else ([], 0)
    test_samples, test_skipped = load_samples(args.test_data) if args.test_data else ([], 0)

    if not val_samples and not args.val_data:
        # No validation dir given: hold out 15% of the training samples.
        split = max(1, int(len(train_samples) * 0.15))
        val_samples = train_samples[-split:]
        train_samples = train_samples[:-split]

    print(
        f"train={len(train_samples)} val={len(val_samples)} test={len(test_samples)} "
        f"(skipped unlabeled: {skipped + val_skipped + test_skipped})"
    )

    report = train(
        train_samples,
        out_dir=args.out_dir,
        val_samples=val_samples,
        test_samples=test_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lstm_units=tuple(args.lstm_units),
        seed=args.seed,
    )

    print(json.dumps({k: v for k, v in report.items() if k != "loss_history"}, indent=2)[:2000])
    print("loss history:", [round(v, 4) for v in report["loss_history"]])
    print(f"\nBundle written to {report['out_dir']}")
    print(f"Run the service with: python -m ocr_service --model-path {report['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
