"""Renders and displays a new image after each effective character update."""

from __future__ import annotations

from eink_dnd_book.character.models import CharacterSnapshot
from eink_dnd_book.character.service import CharacterService
from eink_dnd_book.display.ports import Display, Renderer


class DisplayUpdater:
    """Subscribes to a CharacterService and refreshes the display on change."""

    def __init__(
        self,
        service: CharacterService,
        renderer: Renderer,
        display: Display,
    ) -> None:
        self._service = service
        self._renderer = renderer
        self._display = display
        self._last_revision = -1

    def start(self) -> None:
        """Render the current snapshot and subscribe to future updates."""
        self.refresh()
        self._service.subscribe(self._on_snapshot)

    def stop(self) -> None:
        """Unsubscribe from the service."""
        self._service.unsubscribe(self._on_snapshot)

    def refresh(self) -> None:
        """Render and show the current snapshot if it is new."""
        self._show(self._service.get_snapshot())

    def _on_snapshot(self, snapshot: CharacterSnapshot) -> None:
        self._show(snapshot)

    def _show(self, snapshot: CharacterSnapshot) -> None:
        if snapshot.revision == self._last_revision:
            return
        self._last_revision = snapshot.revision
        self._display.show(self._renderer.render(snapshot))
