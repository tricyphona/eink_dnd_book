"""Grayscale Pillow renderer for development and testing.

Defaults to the 1872x1404 resolution of the target IT8951 panel so
development output matches the physical device.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from eink_dnd_book.character.models import CharacterSnapshot

DEFAULT_WIDTH = 1872
DEFAULT_HEIGHT = 1404

_BACKGROUND = 255
_FOREGROUND = 0
_MARGIN = 60

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVuSans.ttf",
)


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


class PillowRenderer:
    """Renders a character sheet as a grayscale PIL image."""

    def __init__(self, width: int = DEFAULT_WIDTH, height: int = DEFAULT_HEIGHT) -> None:
        self.width = width
        self.height = height
        self._title_font = _load_font(72)
        self._heading_font = _load_font(48)
        self._body_font = _load_font(36)
        self._small_font = _load_font(28)

    def render(self, snapshot: CharacterSnapshot) -> Image.Image:
        """Render the snapshot to a new grayscale image."""
        image = Image.new("L", (self.width, self.height), _BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.rectangle(
            (_MARGIN // 2, _MARGIN // 2, self.width - _MARGIN // 2, self.height - _MARGIN // 2),
            outline=_FOREGROUND,
            width=4,
        )

        x = _MARGIN
        y = _MARGIN
        draw.text((x, y), snapshot.name, font=self._title_font, fill=_FOREGROUND)
        y += 90
        subtitle = f"{snapshot.character_class} {snapshot.level} - {snapshot.ruleset.label}"
        draw.text((x, y), subtitle, font=self._heading_font, fill=_FOREGROUND)
        y += 80
        draw.line((x, y, self.width - _MARGIN, y), fill=_FOREGROUND, width=2)
        y += 30

        health = snapshot.health
        draw.text(
            (x, y),
            f"HP {health.current}/{health.maximum}",
            font=self._heading_font,
            fill=_FOREGROUND,
        )
        y += 70
        if health.temporary:
            draw.text(
                (x, y),
                f"Temporary HP {health.temporary}",
                font=self._body_font,
                fill=_FOREGROUND,
            )
            y += 50

        bar_width = self.width - 2 * _MARGIN
        bar_top = y
        draw.rectangle((x, bar_top, x + bar_width, bar_top + 40), outline=_FOREGROUND, width=3)
        filled = int(bar_width * health.current / health.maximum)
        if filled:
            draw.rectangle((x, bar_top, x + filled, bar_top + 40), fill=_FOREGROUND)
        y += 80

        status = f"AC {snapshot.armor_class}    Revision {snapshot.revision}"
        draw.text((x, y), status, font=self._body_font, fill=_FOREGROUND)
        y += 80

        column_width = (self.width - 2 * _MARGIN) // 6
        for index, (label, modifier) in enumerate(snapshot.abilities.modifiers().items()):
            column_x = x + index * column_width
            score = getattr(snapshot.abilities, _ABILITY_FIELDS[label])
            draw.text((column_x, y), label, font=self._small_font, fill=_FOREGROUND)
            draw.text((column_x, y + 34), str(score), font=self._heading_font, fill=_FOREGROUND)
            sign = f"+{modifier}" if modifier >= 0 else str(modifier)
            draw.text((column_x, y + 94), sign, font=self._body_font, fill=_FOREGROUND)

        footer = f"eink_dnd_book dev render - {self.width}x{self.height} grayscale"
        draw.text(
            (x, self.height - _MARGIN - 40),
            footer,
            font=self._small_font,
            fill=_FOREGROUND,
        )
        return image


_ABILITY_FIELDS = {
    "STR": "strength",
    "DEX": "dexterity",
    "CON": "constitution",
    "INT": "intelligence",
    "WIS": "wisdom",
    "CHA": "charisma",
}
