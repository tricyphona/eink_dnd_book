# Architecture

`eink_dnd_book` is an MPMB-compatible D&D character device targeting an
E-ink display. It supports D&D 2014 (5e) and D&D 2024 (5.5e), renders
configurable character sheets rather than fixed character-specific bitmaps,
and keeps character storage local-first as JSON (never pickles).

## Project layout

```
eink_dnd_book/
  character/   immutable models, updates, thread-safe state service
  display/     renderer/display ports, Pillow renderer, atomic image output
  touch/       geometry, events, view regions, input router, evdev source
  ocr/         backend-independent recognition ports
tests/         hardware-independent test suite
docs/          this document
```

## Update flow

```
Damage/Healing/TemporaryHp update
        │
        ▼
CharacterService.apply()  ── no-op? ──► returns current snapshot, no notification
        │ effective (revision + 1)
        ▼
subscribers notified (outside the service lock)
        │
        ▼
DisplayUpdater ──► Renderer.render(snapshot) ──► Display.show(image)
```

- `character/models.py` defines immutable (frozen) ruleset, ability-score,
  health, and character-snapshot models. Snapshots carry a `revision` that
  increments on every effective update.
- `character/updates.py` applies damage, healing, and temporary-HP updates
  with no-op detection. Damage follows the D&D temporary-HP rule
  (temporary HP absorbs damage first, leftovers carry to current HP);
  healing caps at maximum HP; temporary HP does not stack (a new pool
  replaces the current one only when higher).
- `character/service.py` owns the current snapshot behind a lock and
  notifies subscribers only on effective updates. Subscribers run outside
  the lock so they can call back into the service.
- `display/updater.py` subscribes to the service and re-renders only when
  the revision changes, so the panel is never refreshed for no-op updates.

## Display

- `display/ports.py` defines the `Renderer` and `Display` protocols; the
  application depends only on these.
- `display/renderer.py` is a grayscale Pillow development renderer
  defaulting to 1872x1404, the target IT8951 panel resolution.
- `display/image_file.py` writes PNG and BMP atomically (temp file +
  `os.replace`) and adapts file output to the `Display` port.
- The physical IT8951 adapter is **not implemented**; it will be a C++
  display worker behind the `Display` port.

## Input modes

`touch/router.py` routes events in two modes:

- **Navigation**: declarative `ViewRegion` rectangles are hit-tested; a
  tap (press and release inside the same region) dispatches a navigation
  action.
- **OCR capture**: each contact is collected into a `Stroke` for
  handwriting recognition. Inference never runs in the input-reading loop.

`touch/evdev.py` translates Linux multitouch type-B events (slots,
tracking IDs, `SYN_REPORT`) into timestamped `TouchEvent`s. The
translation is pure and unit-tested without hardware. Coordinate rotation,
calibration, and physical-device latency still require validation on the
real panel.

## OCR decision

- `ocr/ports.py` defines `Recognizer`, `RecognitionResult`, and
  `UnavailableBackendError`; no TensorFlow, Keras, or YOLO dependency is
  imposed on the core.
- The existing Keras model remains the compatibility target for the first
  backend. YOLO requires separate evaluation and training before it can
  back the same interface.
- Recognition runs after capture completes, never while reading input.

## Hardware and data next steps

1. C++ IT8951 display worker implementing the `Display` port.
2. Validate evdev rotation, calibration, and latency on the physical
   touchscreen.
3. ESP32 UART control of SK6812 lighting as a later component.
4. MPMB character import: obtain real MPMB exported files before
   implementing the importer.
5. Local-first JSON character storage and a future web interface.
