"""Routes touch events between navigation and OCR-capture modes.

In navigation mode a tap (press and release inside the same region)
dispatches a navigation action. In OCR-capture mode each contact is
collected into a stroke for handwriting recognition. Inference never runs
in this input-reading path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum

from eink_dnd_book.touch.geometry import Point, Stroke
from eink_dnd_book.touch.models import TouchEvent, TouchPhase
from eink_dnd_book.touch.views import ViewRegion, hit_test


class InputMode(Enum):
    """The two touch input modes of the device."""

    NAVIGATION = "navigation"
    OCR_CAPTURE = "ocr_capture"


class TouchRouter:
    """Dispatches touch events according to the active input mode."""

    def __init__(
        self,
        regions: Sequence[ViewRegion] = (),
        on_navigate: Callable[[ViewRegion], None] | None = None,
        on_stroke: Callable[[Stroke], None] | None = None,
    ) -> None:
        self._regions = list(regions)
        self._on_navigate = on_navigate
        self._on_stroke = on_stroke
        self._mode = InputMode.NAVIGATION
        self._contacts: dict[int, list[Point]] = {}
        self._pressed: dict[int, ViewRegion] = {}

    @property
    def mode(self) -> InputMode:
        """The active input mode."""
        return self._mode

    def set_mode(self, mode: InputMode) -> None:
        """Switch modes, discarding any in-progress contacts."""
        self._mode = mode
        self._contacts.clear()
        self._pressed.clear()

    def handle(self, event: TouchEvent) -> None:
        """Handle one touch event."""
        if event.phase is TouchPhase.BEGAN:
            self._begin(event)
        elif event.phase is TouchPhase.MOVED:
            self._move(event)
        elif event.phase is TouchPhase.ENDED:
            self._end(event, cancelled=False)
        elif event.phase is TouchPhase.CANCELLED:
            self._end(event, cancelled=True)

    def _begin(self, event: TouchEvent) -> None:
        self._contacts[event.contact_id] = [event.point]
        if self._mode is InputMode.NAVIGATION:
            region = hit_test(self._regions, event.point)
            if region is not None:
                self._pressed[event.contact_id] = region

    def _move(self, event: TouchEvent) -> None:
        contact = self._contacts.get(event.contact_id)
        if contact is not None:
            contact.append(event.point)

    def _end(self, event: TouchEvent, cancelled: bool) -> None:
        contact = self._contacts.pop(event.contact_id, None)
        if contact is None:
            return
        contact.append(event.point)
        if cancelled:
            self._pressed.pop(event.contact_id, None)
            return
        if self._mode is InputMode.NAVIGATION:
            self._finish_navigation(event)
        elif self._mode is InputMode.OCR_CAPTURE and self._on_stroke is not None:
            self._on_stroke(Stroke(points=tuple(contact)))

    def _finish_navigation(self, event: TouchEvent) -> None:
        pressed = self._pressed.pop(event.contact_id, None)
        if pressed is None or self._on_navigate is None:
            return
        released = hit_test(self._regions, event.point)
        if released is not None and released.name == pressed.name:
            self._on_navigate(pressed)
