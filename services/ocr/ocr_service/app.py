"""HTTP API for the OCR service.

POST /recognize accepts an image either as a raw request body (any format PIL can
open: BMP, PNG, JPEG) or as a multipart form upload in the 'file' field, and returns
the recognized text plus per-segment results.

With collect_dir set, every request image is also written to disk as
img_<predicted>_<timestamp>.<ext> plus a .json sidecar (predicted text,
confidence). Empty results are saved as img_unknown_<timestamp>.<ext>.
This is the deliberate replacement for the original project's per-call
disk writes: collected files are directly usable as training data (rename
mislabels, then rerun scripts/train.py).
"""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from PIL import Image, UnidentifiedImageError

from ocr_service.preprocessing import EmptyImageError
from ocr_service.recognizer import Recognition, Recognizer

_SAFE_LABEL = re.compile(r"[^0-9A-Za-z+\-.]")


def _safe_label(text: str) -> str:
    label = _SAFE_LABEL.sub("", text)[:32]
    return label or "unknown"


_FORMAT_SUFFIX = {"JPEG": ".jpg", "PNG": ".png", "BMP": ".bmp", "GIF": ".gif", "TIFF": ".tiff"}


def _collect(
    collect_dir: Path, image: Image.Image, data: bytes, result: Recognition | None
) -> None:
    collect_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.time_ns()}"
    suffix = _FORMAT_SUFFIX.get(image.format or "", ".png")
    if result is None or not result.text:
        stem = f"img_unknown_{stamp}"
    else:
        stem = f"img_{_safe_label(result.text)}_{stamp}"
    image_path = collect_dir / f"{stem}{suffix}"
    image_path.write_bytes(data)
    sidecar = {
        "predicted": result.text if result else "",
        "confidence": (
            round(sum(s.confidence for s in result.segments) / len(result.segments), 4)
            if result and result.segments
            else 0.0
        ),
        "file": image_path.name,
    }
    image_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")


def create_app(recognizer: Recognizer, collect_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="eink_dnd_book OCR service", version="0.2.0")
    collector = Path(collect_dir) if collect_dir else None

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "recognizer": type(recognizer).__name__,
            "collect_dir": str(collector) if collector else None,
        }

    @app.post("/recognize")
    async def recognize(request: Request) -> dict:
        data = await _read_image_bytes(request)
        if not data:
            raise HTTPException(status_code=400, detail="no image data in request body")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="unsupported or corrupt image") from exc
        try:
            result = recognizer.recognize(image)
        except EmptyImageError as exc:
            if collector:
                _collect(collector, image, data, None)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if collector:
            _collect(collector, image, data, result)
        return {
            "text": result.text,
            "segments": [asdict(segment) for segment in result.segments],
        }

    return app


async def _read_image_bytes(request: Request) -> bytes:
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            return b""
        return await upload.read()
    return await request.body()
