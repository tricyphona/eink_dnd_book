"""Linux evdev multitouch type-B translation.

The translation is pure: it maps raw evdev events to TouchEvents without
touching a device, so it is testable without hardware or the evdev
package. Type-B devices report per-slot state: ABS_MT_SLOT selects the
slot, ABS_MT_TRACKING_ID identifies the contact (-1 ends it), and
SYN_REPORT marks a complete sample.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from eink_dnd_book.touch.geometry import Point
from eink_dnd_book.touch.models import TouchEvent, TouchPhase

if TYPE_CHECKING:
    import evdev

EV_SYN = 0x00
EV_ABS = 0x03
SYN_REPORT = 0x00
ABS_MT_SLOT = 0x2F
ABS_MT_POSITION_X = 0x35
ABS_MT_POSITION_Y = 0x36
ABS_MT_TRACKING_ID = 0x39
TRACKING_ID_RELEASED = -1


class RawEvent(Protocol):
    """Minimal shape of an evdev input event used by the translation."""

    type: int
    code: int
    value: int


@dataclass
class _SlotState:
    tracking_id: int | None = None
    x: float = 0.0
    y: float = 0.0
    pending: TouchPhase | None = None


def translate(
    events: Iterable[RawEvent],
    timestamp: Callable[[], float] = time.monotonic,
) -> Iterator[TouchEvent]:
    """Translate raw evdev type-B events into TouchEvents.

    Events are emitted at SYN_REPORT boundaries so each TouchEvent carries
    a complete sample. A new tracking ID produces BEGAN, position changes
    produce MOVED, and a released tracking ID produces ENDED.
    """
    slots: dict[int, _SlotState] = {}
    current_slot = 0

    def state_for(index: int) -> _SlotState:
        if index not in slots:
            slots[index] = _SlotState()
        return slots[index]

    for raw in events:
        if raw.type == EV_ABS:
            if raw.code == ABS_MT_SLOT:
                current_slot = raw.value
            elif raw.code == ABS_MT_TRACKING_ID:
                state = state_for(current_slot)
                if raw.value == TRACKING_ID_RELEASED:
                    if state.tracking_id is not None:
                        state.pending = TouchPhase.ENDED
                else:
                    state.tracking_id = raw.value
                    state.pending = TouchPhase.BEGAN
            elif raw.code == ABS_MT_POSITION_X:
                state = state_for(current_slot)
                state.x = float(raw.value)
                if state.tracking_id is not None and state.pending is None:
                    state.pending = TouchPhase.MOVED
            elif raw.code == ABS_MT_POSITION_Y:
                state = state_for(current_slot)
                state.y = float(raw.value)
                if state.tracking_id is not None and state.pending is None:
                    state.pending = TouchPhase.MOVED
        elif raw.type == EV_SYN and raw.code == SYN_REPORT:
            for state in slots.values():
                if state.pending is None or state.tracking_id is None:
                    continue
                yield TouchEvent(
                    phase=state.pending,
                    point=Point(state.x, state.y),
                    contact_id=state.tracking_id,
                    timestamp=timestamp(),
                )
                if state.pending is TouchPhase.ENDED:
                    state.tracking_id = None
                state.pending = None


class EvdevTouchSource:
    """TouchSource backed by a Linux evdev multitouch device (type B)."""

    def __init__(self, device_path: str) -> None:
        self._device_path = device_path
        self._device: evdev.InputDevice | None = None

    def events(self) -> Iterator[TouchEvent]:
        """Yield translated touch events from the device read loop."""
        device = self._open()
        self._device = device
        try:
            yield from translate(device.read_loop())
        finally:
            self.close()

    def close(self) -> None:
        """Close the underlying device if it is open."""
        device, self._device = self._device, None
        if device is not None:
            device.close()

    def _open(self) -> evdev.InputDevice:
        try:
            import evdev
        except ImportError as exc:
            raise RuntimeError(
                "evdev is required for touch input; install the 'evdev' extra on Linux"
            ) from exc
        return evdev.InputDevice(self._device_path)
