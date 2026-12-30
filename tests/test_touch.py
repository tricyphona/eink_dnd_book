"""Tests for touch geometry, routing, and evdev translation."""

from __future__ import annotations

from typing import NamedTuple

from eink_dnd_book.touch.evdev import (
    ABS_MT_POSITION_X,
    ABS_MT_POSITION_Y,
    ABS_MT_SLOT,
    ABS_MT_TRACKING_ID,
    EV_ABS,
    EV_SYN,
    SYN_REPORT,
    translate,
)
from eink_dnd_book.touch.geometry import Point, Rect, Stroke
from eink_dnd_book.touch.models import TouchEvent, TouchPhase
from eink_dnd_book.touch.router import InputMode, TouchRouter
from eink_dnd_book.touch.views import ViewRegion, hit_test


class _Raw(NamedTuple):
    type: int
    code: int
    value: int


def test_view_hit_testing() -> None:
    regions = [
        ViewRegion("next", Rect(0, 0, 100, 100)),
        ViewRegion("prev", Rect(200, 0, 100, 100)),
    ]

    assert hit_test(regions, Point(50, 50)) == regions[0]
    assert hit_test(regions, Point(250, 50)) == regions[1]
    assert hit_test(regions, Point(150, 50)) is None
    assert Rect(0, 0, 100, 100).contains(Point(100, 100))  # edges inclusive

    stroke = Stroke(points=(Point(0, 0), Point(10, 20), Point(5, 5)))
    assert stroke.bounds == Rect(left=0, top=0, width=10, height=20)
    assert Stroke(points=()).bounds is None


def test_router_navigation_and_capture_modes() -> None:
    navigated: list[str] = []
    strokes: list[Stroke] = []
    router = TouchRouter(
        regions=[ViewRegion("next", Rect(0, 0, 100, 100))],
        on_navigate=lambda region: navigated.append(region.name),
        on_stroke=strokes.append,
    )

    # Navigation mode: a tap inside the region dispatches an action.
    router.handle(TouchEvent(TouchPhase.BEGAN, Point(50, 50), contact_id=1, timestamp=0.0))
    router.handle(TouchEvent(TouchPhase.ENDED, Point(50, 50), contact_id=1, timestamp=0.1))
    assert navigated == ["next"]
    assert strokes == []

    # A release outside the pressed region does not dispatch.
    router.handle(TouchEvent(TouchPhase.BEGAN, Point(50, 50), contact_id=2, timestamp=0.2))
    router.handle(TouchEvent(TouchPhase.ENDED, Point(500, 500), contact_id=2, timestamp=0.3))
    assert navigated == ["next"]

    # OCR-capture mode: contacts are collected into strokes, no navigation.
    router.set_mode(InputMode.OCR_CAPTURE)
    router.handle(TouchEvent(TouchPhase.BEGAN, Point(10, 10), contact_id=3, timestamp=1.0))
    router.handle(TouchEvent(TouchPhase.MOVED, Point(20, 20), contact_id=3, timestamp=1.1))
    router.handle(TouchEvent(TouchPhase.ENDED, Point(30, 30), contact_id=3, timestamp=1.2))

    assert navigated == ["next"]
    assert len(strokes) == 1
    assert strokes[0].points == (Point(10, 10), Point(20, 20), Point(30, 30))


def test_evdev_type_b_translation() -> None:
    events = [
        _Raw(EV_ABS, ABS_MT_SLOT, 0),
        _Raw(EV_ABS, ABS_MT_TRACKING_ID, 42),
        _Raw(EV_ABS, ABS_MT_POSITION_X, 100),
        _Raw(EV_ABS, ABS_MT_POSITION_Y, 200),
        _Raw(EV_SYN, SYN_REPORT, 0),
        _Raw(EV_ABS, ABS_MT_POSITION_X, 110),
        _Raw(EV_SYN, SYN_REPORT, 0),
        _Raw(EV_ABS, ABS_MT_TRACKING_ID, -1),
        _Raw(EV_SYN, SYN_REPORT, 0),
    ]

    translated = list(translate(events, timestamp=lambda: 1.0))

    assert [event.phase for event in translated] == [
        TouchPhase.BEGAN,
        TouchPhase.MOVED,
        TouchPhase.ENDED,
    ]
    assert translated[0].point == Point(100, 200)
    assert translated[0].contact_id == 42
    assert translated[0].timestamp == 1.0
    assert translated[1].point == Point(110, 200)
    assert translated[2].point == Point(110, 200)
