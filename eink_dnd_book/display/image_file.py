"""Atomic PNG and BMP image output.

Images are written to a temporary file in the target directory and then
moved into place with os.replace, so a reader never sees a partial file.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PIL import Image

_SUPPORTED_FORMATS = {".png": "PNG", ".bmp": "BMP"}


class ImageFileWriter:
    """Writes PIL images to disk atomically as PNG or BMP."""

    def write(self, image: Image.Image, path: str | Path) -> Path:
        """Write the image to path and return the target path."""
        target = Path(path)
        image_format = _SUPPORTED_FORMATS.get(target.suffix.lower())
        if image_format is None:
            raise ValueError(f"unsupported image format: {target.suffix or '(none)'}")
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".tmp")
        os.close(fd)
        try:
            image.save(temp_name, format=image_format)
            os.replace(temp_name, target)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        return target


class ImageFileDisplay:
    """Display port that writes each shown image to a file."""

    def __init__(self, path: str | Path, writer: ImageFileWriter | None = None) -> None:
        self.path = Path(path)
        self._writer = writer or ImageFileWriter()

    def show(self, image: Image.Image) -> None:
        """Write the image to the configured path."""
        self._writer.write(image, self.path)
