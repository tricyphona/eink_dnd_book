"""Renderer and display interfaces.

These ports keep the application independent of any concrete rendering
library or hardware adapter. The physical IT8951 display worker (C++) will
implement the Display port later.
"""

from __future__ import annotations

from typing import Protocol

from PIL import Image

from eink_dnd_book.character.models import CharacterSnapshot


class Renderer(Protocol):
    """Turns a character snapshot into a grayscale image."""

    def render(self, snapshot: CharacterSnapshot) -> Image.Image:
        """Render the snapshot to a PIL image."""
        ...


class Display(Protocol):
    """Outputs a rendered image to a physical or file-backed display."""

    def show(self, image: Image.Image) -> None:
        """Present the image on the display."""
        ...
