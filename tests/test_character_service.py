"""Tests for the thread-safe character service."""

from __future__ import annotations

from collections.abc import Callable

from eink_dnd_book.character.models import CharacterSnapshot
from eink_dnd_book.character.service import CharacterService
from eink_dnd_book.character.updates import Damage


def test_subscriber_notified_on_effective_update(
    make_snapshot: Callable[..., CharacterSnapshot],
) -> None:
    service = CharacterService(make_snapshot())
    seen: list[CharacterSnapshot] = []
    service.subscribe(seen.append)

    updated = service.apply(Damage(3))

    assert seen == [updated]
    assert service.get_snapshot() is updated
    assert updated.revision == 1


def test_no_notification_on_noop(make_snapshot: Callable[..., CharacterSnapshot]) -> None:
    service = CharacterService(make_snapshot(current=0, temporary=0))
    seen: list[CharacterSnapshot] = []
    service.subscribe(seen.append)

    result = service.apply(Damage(3))

    assert seen == []
    assert result.revision == 0
    assert service.get_snapshot() is result


def test_unsubscribe_stops_notifications(
    make_snapshot: Callable[..., CharacterSnapshot],
) -> None:
    service = CharacterService(make_snapshot())
    seen: list[CharacterSnapshot] = []
    service.subscribe(seen.append)
    service.unsubscribe(seen.append)

    service.apply(Damage(3))

    assert seen == []
