"""Tests for trim/split and segment preprocessing (no model required)."""

import numpy as np
from ocr_service.preprocessing import preprocess_segment, trim
from PIL import Image, ImageDraw


def _two_digit_image() -> Image.Image:
    image = Image.new("RGB", (120, 60), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 30, 50), fill=(0, 0, 0))
    draw.rectangle((80, 10, 100, 50), fill=(0, 0, 0))
    return image


def test_trim_splits_on_white_columns() -> None:
    segments = trim(_two_digit_image())
    assert len(segments) == 2


def test_trim_returns_empty_for_blank_image() -> None:
    assert trim(Image.new("RGB", (50, 50), (255, 255, 255))) == []


def test_preprocess_segment_shape_dtype_and_range() -> None:
    segment = trim(_two_digit_image())[0]
    out = preprocess_segment(segment)
    assert out.shape == (48, 64, 1)
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert float(out.min()) < 0.5  # ink survived preprocessing
