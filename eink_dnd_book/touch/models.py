"""Touch input models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from eink_dnd_book.touch.geometry import Point


class TouchPhase(Enum):
    """Lifecycle phase of a touch contact."""

    BEGAN = "began"
    MOVED = "moved"
    ENDED = "ended"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class TouchEvent:
    """A single timestamped touch sample for one contact."""

    phase: TouchPhase
    point: Point
    contact_id: int
    timestamp: float
