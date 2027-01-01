"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from eink_dnd_book.character.models import (
    DND_2014,
    AbilityScores,
    CharacterSnapshot,
    Health,
)


@pytest.fixture
def make_snapshot() -> Callable[..., CharacterSnapshot]:
    """Factory for a fighter snapshot with configurable health and revision."""

    def factory(
        current: int = 32,
        maximum: int = 40,
        temporary: int = 5,
        revision: int = 0,
    ) -> CharacterSnapshot:
        return CharacterSnapshot(
            name="Kethra Stonehand",
            ruleset=DND_2014,
            character_class="Fighter",
            level=3,
            armor_class=18,
            abilities=AbilityScores(
                strength=16,
                dexterity=12,
                constitution=14,
                intelligence=10,
                wisdom=13,
                charisma=8,
            ),
            health=Health(current=current, maximum=maximum, temporary=temporary),
            revision=revision,
        )

    return factory
