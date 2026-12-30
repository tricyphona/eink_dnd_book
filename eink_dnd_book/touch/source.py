"""Touch source interface."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from eink_dnd_book.touch.models import TouchEvent


class TouchSource(Protocol):
    """A source of timestamped touch events."""

    def events(self) -> Iterator[TouchEvent]:
        """Yield touch events as they arrive."""
        ...

    def close(self) -> None:
        """Release any underlying device resources."""
        ...
