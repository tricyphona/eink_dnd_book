"""Image preprocessing for the OCR service.

Ported from the eik_character_sheet project (standard_classes/image_custom_functions.py
and ocr/read_predict_image.py) with the TensorFlow ops replaced by PIL/numpy, so the
service runs on any Keras backend. Behavior matches the original:

- trim(): crop to the ink bounding box (background color = pixel (0, 0)), then split
  on fully-background vertical columns into one segment per character.
- preprocess_segment(): grayscale, aspect-preserving resize into a 64x48 box,
  symmetric white padding (extra pixel on top/left when odd), transpose + horizontal
  flip, scale to [0, 1]. Output shape (48, 64, 1) float32, matching the model input.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageChops

SEGMENT_WIDTH = 48
SEGMENT_HEIGHT = 64


class EmptyImageError(ValueError):
    """Raised when an image contains no ink to recognize."""


def _crop(im: Image.Image, background) -> Image.Image | None:
    bg = Image.new(im.mode, im.size, background)
    bbox = ImageChops.difference(im, bg).getbbox()
    if bbox:
        return im.crop(bbox)
    return None


def _split(im: Image.Image, background) -> list[Image.Image]:
    white_line = Image.new(im.mode, (1, im.height), background)
    for x in range(im.width):
        line = im.crop((x, 0, x + 1, im.height))
        if line.tobytes() == white_line.tobytes():
            parts: list[Image.Image] = []
            for half in (
                im.crop((0, 0, x, im.height)),
                im.crop((x + 1, 0, im.width, im.height)),
            ):
                cropped = _crop(half, background)
                if cropped is not None:
                    parts.extend(_split(cropped, background))
            return parts
    return [im]


def trim(im: Image.Image) -> list[Image.Image]:
    """Split an image into per-character segments; [] when there is no ink."""
    background = im.getpixel((0, 0))
    cropped = _crop(im, background)
    if cropped is None:
        return []
    return _split(cropped, background)


def _tf_bilinear_resize(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """TF-style ResizeBilinear: half-pixel centers, no antialias, clamped edges.

    Matches tf.image.resize(method=bilinear, antialias=false), which the original
    project uses. PIL's resize widens its filter when downsampling, which measurably
    changes the model input for the 2-6x downscales in this dataset.
    """
    H, W = img.shape
    ys = np.clip((np.arange(out_h) + 0.5) * H / out_h - 0.5, 0, H - 1)
    xs = np.clip((np.arange(out_w) + 0.5) * W / out_w - 0.5, 0, W - 1)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def preprocess_segment(
    im: Image.Image,
    width: int = SEGMENT_WIDTH,
    height: int = SEGMENT_HEIGHT,
) -> np.ndarray:
    """Prepare one character segment for the model.

    Returns an array of shape (width, height, 1), float32, values in [0, 1].
    """
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = gray.shape
    scale = min(height / h, width / w)
    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))
    resized = _tf_bilinear_resize(gray, new_h, new_w)
    pad_h = height - new_h
    pad_w = width - new_w
    top = pad_h // 2 + pad_h % 2
    left = pad_w // 2 + pad_w % 2
    padded = np.pad(resized, ((top, pad_h - top), (left, pad_w - left)), constant_values=255)
    out = np.flip(padded.T, axis=1)
    return (out / 255.0)[:, :, None].astype(np.float32)
