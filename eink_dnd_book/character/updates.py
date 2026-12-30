"""Character updates with no-op detection and revision increments.

Damage follows the D&D temporary-HP rule: temporary hit points absorb
damage first and any leftover damage carries over to current HP. Healing
restores current HP up to the maximum and never touches temporary HP.
Temporary-HP updates follow the non-stacking rule: a new pool replaces the
current one only when it is higher.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from eink_dnd_book.character.models import CharacterSnapshot, Health


@dataclass(frozen=True)
class Damage:
    """Deal damage to a character."""

    amount: int


@dataclass(frozen=True)
class Healing:
    """Restore hit points to a character."""

    amount: int


@dataclass(frozen=True)
class TemporaryHp:
    """Grant a temporary hit point pool."""

    amount: int


Update = Damage | Healing | TemporaryHp


def apply_update(snapshot: CharacterSnapshot, update: Update) -> CharacterSnapshot:
    """Apply an update, returning the same snapshot when it is a no-op.

    Effective updates return a new snapshot with the revision incremented.
    """
    if isinstance(update, Damage):
        return _apply_damage(snapshot, update.amount)
    if isinstance(update, Healing):
        return _apply_healing(snapshot, update.amount)
    if isinstance(update, TemporaryHp):
        return _apply_temporary_hp(snapshot, update.amount)
    raise TypeError(f"unsupported update: {update!r}")


def _apply_damage(snapshot: CharacterSnapshot, amount: int) -> CharacterSnapshot:
    if amount <= 0:
        return snapshot
    health = snapshot.health
    if health.current == 0 and health.temporary == 0:
        return snapshot
    absorbed = min(health.temporary, amount)
    carried = amount - absorbed
    new_health = Health(
        current=max(0, health.current - carried),
        maximum=health.maximum,
        temporary=health.temporary - absorbed,
    )
    return replace(snapshot, health=new_health, revision=snapshot.revision + 1)


def _apply_healing(snapshot: CharacterSnapshot, amount: int) -> CharacterSnapshot:
    if amount <= 0:
        return snapshot
    health = snapshot.health
    healed = min(health.maximum, health.current + amount)
    if healed == health.current:
        return snapshot
    new_health = replace(health, current=healed)
    return replace(snapshot, health=new_health, revision=snapshot.revision + 1)


def _apply_temporary_hp(snapshot: CharacterSnapshot, amount: int) -> CharacterSnapshot:
    if amount <= snapshot.health.temporary:
        return snapshot
    new_health = replace(snapshot.health, temporary=amount)
    return replace(snapshot, health=new_health, revision=snapshot.revision + 1)
