"""Tests for character updates, no-op detection, and revisions."""

from __future__ import annotations

from collections.abc import Callable

from eink_dnd_book.character.models import CharacterSnapshot
from eink_dnd_book.character.updates import Damage, Healing, TemporaryHp, apply_update


def test_damage_effective(make_snapshot: Callable[..., CharacterSnapshot]) -> None:
    # Temporary HP absorbs damage first.
    updated = apply_update(make_snapshot(), Damage(3))
    assert updated.health.temporary == 2
    assert updated.health.current == 32
    assert updated.revision == 1

    # Leftover damage carries over to current HP.
    updated = apply_update(make_snapshot(temporary=2), Damage(5))
    assert updated.health.temporary == 0
    assert updated.health.current == 29
    assert updated.revision == 1

    # Damage never drops HP below zero.
    updated = apply_update(make_snapshot(current=4, temporary=0), Damage(10))
    assert updated.health.current == 0


def test_damage_noop(make_snapshot: Callable[..., CharacterSnapshot]) -> None:
    snapshot = make_snapshot()
    assert apply_update(snapshot, Damage(0)) is snapshot
    assert apply_update(snapshot, Damage(-2)) is snapshot

    unconscious = make_snapshot(current=0, temporary=0)
    assert apply_update(unconscious, Damage(3)) is unconscious


def test_healing(make_snapshot: Callable[..., CharacterSnapshot]) -> None:
    updated = apply_update(make_snapshot(current=30), Healing(5))
    assert updated.health.current == 35
    assert updated.revision == 1

    # Healing caps at maximum HP and never touches temporary HP.
    updated = apply_update(make_snapshot(current=38, temporary=5), Healing(10))
    assert updated.health.current == 40
    assert updated.health.temporary == 5

    # No-op at full HP or for non-positive amounts.
    full = make_snapshot(current=40)
    assert apply_update(full, Healing(5)) is full
    assert apply_update(full, Healing(0)) is full


def test_temporary_hp(make_snapshot: Callable[..., CharacterSnapshot]) -> None:
    updated = apply_update(make_snapshot(temporary=2), TemporaryHp(7))
    assert updated.health.temporary == 7
    assert updated.revision == 1

    # Non-stacking rule: equal or lower pools are no-ops.
    snapshot = make_snapshot(temporary=5)
    assert apply_update(snapshot, TemporaryHp(5)) is snapshot
    assert apply_update(snapshot, TemporaryHp(3)) is snapshot
