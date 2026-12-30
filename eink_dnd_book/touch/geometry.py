"""Shared touch geometry primitives."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Point:
    """A point in display coordinates."""

    x: float
    y: float


@dataclass(frozen=True)
class Rect:
    """An axis-aligned rectangle."""

    left: float
    top: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    def contains(self, point: Point) -> bool:
        """Whether the point lies inside the rectangle (edges inclusive)."""
        return self.left <= point.x <= self.right and self.top <= point.y <= self.bottom


@dataclass(frozen=True)
class Stroke:
    """A collected sequence of points from one touch contact."""

    points: tuple[Point, ...]

    @property
    def bounds(self) -> Rect | None:
        """Bounding box of the stroke, or None when it has no points."""
        if not self.points:
            return None
        xs = [point.x for point in self.points]
        ys = [point.y for point in self.points]
        return Rect(
            left=min(xs),
            top=min(ys),
            width=max(xs) - min(xs),
            height=max(ys) - min(ys),
        )
