"""Tests for the immutable character models."""

from __future__ import annotations

import pytest

from eink_dnd_book.character.models import (
    DND_2014,
    DND_2024,
    AbilityScores,
    CharacterSnapshot,
    Health,
)


def test_ability_modifiers() -> None:
    assert AbilityScores.modifier(10) == 0
    assert AbilityScores.modifier(15) == 2
    assert AbilityScores.modifier(8) == -1
    assert AbilityScores.modifier(1) == -5

    scores = AbilityScores(
        strength=16,
        dexterity=12,
        constitution=14,
        intelligence=10,
        wisdom=13,
        charisma=8,
    )
    assert scores.modifiers() == {
        "STR": 3,
        "DEX": 1,
        "CON": 2,
        "INT": 0,
        "WIS": 1,
        "CHA": -1,
    }


def test_health_validation() -> None:
    with pytest.raises(ValueError, match="maximum"):
        Health(current=10, maximum=0)
    with pytest.raises(ValueError, match="current"):
        Health(current=41, maximum=40)
    with pytest.raises(ValueError, match="current"):
        Health(current=-1, maximum=40)
    with pytest.raises(ValueError, match="temporary"):
        Health(current=10, maximum=40, temporary=-1)

    assert Health(current=0, maximum=40).is_unconscious
    assert not Health(current=1, maximum=40).is_unconscious


def test_snapshot_is_immutable() -> None:
    snapshot = CharacterSnapshot(
        name="Test",
        ruleset=DND_2014,
        character_class="Fighter",
        level=1,
        armor_class=16,
        abilities=AbilityScores(10, 10, 10, 10, 10, 10),
        health=Health(current=10, maximum=10),
    )
    with pytest.raises(AttributeError):
        snapshot.revision = 1  # type: ignore[misc]

    assert DND_2014.year == 2014
    assert DND_2024.code == "5.5e"
    assert snapshot.revision == 0
