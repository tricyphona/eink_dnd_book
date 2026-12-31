"""Command-line entry point: python -m ocr_service"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "artifacts" / "ocr" / "detect_numbers_prediction.keras"
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ocr_service",
        description="OCR service for handwritten digits (+, -, 0-9).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8731)
    parser.add_argument(
        "--model-path",
        default=os.environ.get("OCR_MODEL_PATH", str(DEFAULT_MODEL_PATH)),
        help="bundle directory or legacy .keras file (env: OCR_MODEL_PATH)",
    )
    parser.add_argument(
        "--backend",
        default=os.environ.get("KERAS_BACKEND", "jax"),
        help="Keras backend (env: KERAS_BACKEND); jax or torch",
    )
    parser.add_argument(
        "--collect-dir",
        default=os.environ.get("OCR_COLLECT_DIR"),
        help="save every request image as training data (env: OCR_COLLECT_DIR)",
    )
    args = parser.parse_args(argv)

    import uvicorn

    from ocr_service.app import create_app
    from ocr_service.recognizer import KerasRecognizer

    recognizer = KerasRecognizer(args.model_path, backend=args.backend)
    uvicorn.run(
        create_app(recognizer, collect_dir=args.collect_dir),
        host=args.host,
        port=args.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
