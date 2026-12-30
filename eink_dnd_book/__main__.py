"""Demonstration: render an initial character and an updated character.

Run from the repository root:

    python -m eink_dnd_book --output artifacts/character-sheet.png --damage 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

from eink_dnd_book.character.models import (
    DND_2024,
    AbilityScores,
    CharacterSnapshot,
    Health,
)
from eink_dnd_book.character.service import CharacterService
from eink_dnd_book.character.updates import Damage
from eink_dnd_book.display.image_file import ImageFileDisplay, ImageFileWriter
from eink_dnd_book.display.renderer import PillowRenderer
from eink_dnd_book.display.updater import DisplayUpdater


def build_demo_character() -> CharacterSnapshot:
    """A wounded fighter protected by a temporary HP pool."""
    return CharacterSnapshot(
        name="Kethra Stonehand",
        ruleset=DND_2024,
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
        health=Health(current=32, maximum=40, temporary=5),
    )


def _describe(label: str, snapshot: CharacterSnapshot) -> str:
    health = snapshot.health
    return (
        f"{label}: revision {snapshot.revision}, "
        f"HP {health.current}/{health.maximum}, "
        f"temporary HP {health.temporary}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eink_dnd_book", description=__doc__)
    parser.add_argument(
        "--output",
        default="artifacts/character-sheet.png",
        help="path for the updated sheet image (PNG or BMP)",
    )
    parser.add_argument(
        "--damage",
        type=int,
        default=0,
        help="damage to apply before the final render",
    )
    args = parser.parse_args(argv)

    output = Path(args.output)
    initial_path = output.with_name(f"{output.stem}-initial{output.suffix}")

    service = CharacterService(build_demo_character())
    renderer = PillowRenderer()
    writer = ImageFileWriter()

    initial = service.get_snapshot()
    writer.write(renderer.render(initial), initial_path)
    print(_describe("Initial", initial))

    updater = DisplayUpdater(service, renderer, ImageFileDisplay(output, writer))
    updater.start()
    if args.damage:
        service.apply(Damage(args.damage))
    updater.stop()

    updated = service.get_snapshot()
    print(_describe("Updated", updated))
    print(f"Wrote {initial_path}")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
