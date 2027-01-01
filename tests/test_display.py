"""Tests for rendering, atomic image output, and the display updater."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image

from eink_dnd_book.character.models import CharacterSnapshot
from eink_dnd_book.character.service import CharacterService
from eink_dnd_book.character.updates import Damage
from eink_dnd_book.display.image_file import ImageFileWriter
from eink_dnd_book.display.renderer import DEFAULT_HEIGHT, DEFAULT_WIDTH, PillowRenderer
from eink_dnd_book.display.updater import DisplayUpdater


class _FakeDisplay:
    def __init__(self) -> None:
        self.images: list[Image.Image] = []

    def show(self, image: Image.Image) -> None:
        self.images.append(image)


def test_renderer_output(make_snapshot: Callable[..., CharacterSnapshot]) -> None:
    image = PillowRenderer().render(make_snapshot())

    assert image.size == (DEFAULT_WIDTH, DEFAULT_HEIGHT) == (1872, 1404)
    assert image.mode == "L"


def test_atomic_image_write_png_and_bmp(
    make_snapshot: Callable[..., CharacterSnapshot], tmp_path: Path
) -> None:
    writer = ImageFileWriter()
    image = PillowRenderer().render(make_snapshot())

    png = writer.write(image, tmp_path / "sheet.png")
    bmp = writer.write(image, tmp_path / "sheet.bmp")

    with Image.open(png) as reopened:
        assert reopened.format == "PNG"
        assert reopened.size == (1872, 1404)
    with Image.open(bmp) as reopened:
        assert reopened.format == "BMP"

    # Atomic write leaves no temporary files behind.
    assert {path.name for path in tmp_path.iterdir()} == {"sheet.png", "sheet.bmp"}

    with pytest.raises(ValueError, match="unsupported"):
        writer.write(image, tmp_path / "sheet.gif")


def test_updater_displays_after_effective_updates(
    make_snapshot: Callable[..., CharacterSnapshot],
) -> None:
    service = CharacterService(make_snapshot())
    display = _FakeDisplay()
    updater = DisplayUpdater(service, PillowRenderer(), display)

    updater.start()
    assert len(display.images) == 1

    service.apply(Damage(0))  # no-op: no new image
    assert len(display.images) == 1

    service.apply(Damage(3))  # effective: re-render
    assert len(display.images) == 2

    updater.stop()
    service.apply(Damage(3))
    assert len(display.images) == 2
