"""Thread-safe character state with change subscriptions."""

from __future__ import annotations

import threading
from collections.abc import Callable

from eink_dnd_book.character.models import CharacterSnapshot
from eink_dnd_book.character.updates import Update, apply_update

Subscriber = Callable[[CharacterSnapshot], None]


class CharacterService:
    """Owns the current snapshot and notifies subscribers on effective updates.

    Subscribers are called outside the internal lock so they may safely call
    back into the service.
    """

    def __init__(self, initial: CharacterSnapshot) -> None:
        self._lock = threading.RLock()
        self._snapshot = initial
        self._subscribers: list[Subscriber] = []

    def get_snapshot(self) -> CharacterSnapshot:
        """Return the current character snapshot."""
        with self._lock:
            return self._snapshot

    def apply(self, update: Update) -> CharacterSnapshot:
        """Apply an update and notify subscribers if it changed the snapshot."""
        with self._lock:
            new_snapshot = apply_update(self._snapshot, update)
            if new_snapshot.revision == self._snapshot.revision:
                return self._snapshot
            self._snapshot = new_snapshot
            subscribers = list(self._subscribers)
        for subscriber in subscribers:
            subscriber(new_snapshot)
        return new_snapshot

    def subscribe(self, subscriber: Subscriber) -> None:
        """Register a callback invoked with each new effective snapshot."""
        with self._lock:
            self._subscribers.append(subscriber)

    def unsubscribe(self, subscriber: Subscriber) -> None:
        """Remove a previously registered callback."""
        with self._lock:
            self._subscribers.remove(subscriber)
