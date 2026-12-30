"""Immutable character models shared across the application."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Ruleset:
    """A D&D rules edition the device renders and validates against."""

    code: str
    label: str
    year: int


DND_2014 = Ruleset(code="5e", label="D&D 2014 (5e)", year=2014)
DND_2024 = Ruleset(code="5.5e", label="D&D 2024 (5.5e)", year=2024)


@dataclass(frozen=True)
class AbilityScores:
    """The six D&D ability scores."""

    strength: int
    dexterity: int
    constitution: int
    intelligence: int
    wisdom: int
    charisma: int

    @staticmethod
    def modifier(score: int) -> int:
        """Ability modifier for a score, rounded down: (score - 10) // 2."""
        return (score - 10) // 2

    def modifiers(self) -> dict[str, int]:
        """Ability modifiers keyed by short ability name."""
        return {
            "STR": self.modifier(self.strength),
            "DEX": self.modifier(self.dexterity),
            "CON": self.modifier(self.constitution),
            "INT": self.modifier(self.intelligence),
            "WIS": self.modifier(self.wisdom),
            "CHA": self.modifier(self.charisma),
        }


@dataclass(frozen=True)
class Health:
    """Current, maximum, and temporary hit points."""

    current: int
    maximum: int
    temporary: int = 0

    def __post_init__(self) -> None:
        if self.maximum <= 0:
            raise ValueError("maximum HP must be positive")
        if not 0 <= self.current <= self.maximum:
            raise ValueError("current HP must be between 0 and maximum")
        if self.temporary < 0:
            raise ValueError("temporary HP cannot be negative")

    @property
    def is_unconscious(self) -> bool:
        """Whether the character is at 0 HP."""
        return self.current == 0


@dataclass(frozen=True)
class CharacterSnapshot:
    """Immutable view of a character at a given revision."""

    name: str
    ruleset: Ruleset
    character_class: str
    level: int
    armor_class: int
    abilities: AbilityScores
    health: Health
    revision: int = 0
