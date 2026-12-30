"""Declarative view regions and hit-testing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from eink_dnd_book.touch.geometry import Point, Rect


@dataclass(frozen=True)
class ViewRegion:
    """A named, rectangular, tappable region of the screen."""

    name: str
    bounds: Rect


def hit_test(regions: Sequence[ViewRegion], point: Point) -> ViewRegion | None:
    """Return the first region containing the point, if any."""
    for region in regions:
        if region.bounds.contains(point):
            return region
    return None
