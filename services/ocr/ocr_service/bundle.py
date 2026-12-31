"""Model bundle format: export and load trained models without h5py.

Keras' own model.save() needs h5py (no Python 3.15 wheels), so the trainer exports
a bundle instead:

    <out_dir>/model.json     serialized Keras config + metadata + vocabulary
    <out_dir>/weights.npz    weight arrays, keys w0..wN in layer order

The service loads both this bundle format and legacy .keras files (via pyfive).
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ocr_service.decoding import DEFAULT_BLANK_INDEX, DEFAULT_VOCABULARY

BUNDLE_FORMAT = 1


@dataclass
class ModelBundle:
    model: object
    vocabulary: list[str]
    blank_index: int
    unk_index: int
    image_width: int
    image_height: int
    max_label_length: int
    format: str  # 'bundle' or 'keras'


def save_bundle(prediction_model, encoder, out_dir: str | Path, extra: dict | None = None) -> Path:
    """Write model.json + weights.npz for an inference (prediction) model."""
    import keras

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = keras.saving.serialize_keras_object(prediction_model)
    layers_meta = [
        {"name": layer.name, "weight_count": len(layer.weights)}
        for layer in prediction_model.layers
    ]
    arrays = [w.numpy() for layer in prediction_model.layers for w in layer.weights]

    meta = {
        "format": BUNDLE_FORMAT,
        "config": config,
        "layers": layers_meta,
        "vocabulary": list(encoder.vocabulary),
        "max_label_length": encoder.max_len,
        "unk_index": encoder.unk_index,
        "blank_index": encoder.blank_index,
        "pad_index": encoder.pad_index,
        "num_classes": encoder.num_classes,
        "image_width": int(prediction_model.input_shape[1]),
        "image_height": int(prediction_model.input_shape[2]),
    }
    if extra:
        meta["training"] = extra

    (out_dir / "model.json").write_text(json.dumps(meta), encoding="utf-8")
    np.savez(out_dir / "weights.npz", **{f"w{i}": a for i, a in enumerate(arrays)})
    return out_dir


def _assign_weights(model, meta: dict, npz_path: Path) -> None:
    npz = np.load(npz_path)
    keys = sorted(npz.files, key=lambda k: int(k[1:]))
    arrays = [npz[k] for k in keys]
    idx = 0
    for layer_meta in meta["layers"]:
        count = int(layer_meta["weight_count"])
        if count == 0:
            continue
        layer = model.get_layer(layer_meta["name"])
        layer.set_weights(arrays[idx : idx + count])
        idx += count
    if idx != len(arrays):
        raise ValueError(f"weight count mismatch: used {idx} of {len(arrays)} arrays")


def _load_legacy_keras(path: Path, backend: str) -> ModelBundle:
    """Load an original-project .keras file (config.json + model.weights.h5)."""
    from ocr_service.weights import load_weights_into_model

    os.environ["KERAS_BACKEND"] = backend
    import keras

    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))
        model = keras.saving.deserialize_keras_object(config)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            archive.extract("model.weights.h5", tmp)
            load_weights_into_model(model, Path(tmp) / "model.weights.h5")

    sidecar = path.with_suffix(".vocab.json")
    if sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        vocabulary = list(meta["vocabulary"])
    else:
        vocabulary = list(DEFAULT_VOCABULARY)
    blank_index = int(model.output_shape[-1]) - 1
    if blank_index <= 0:
        blank_index = DEFAULT_BLANK_INDEX
    input_shape = model.input_shape
    return ModelBundle(
        model=model,
        vocabulary=vocabulary,
        blank_index=blank_index,
        unk_index=blank_index - 1,
        image_width=int(input_shape[1]),
        image_height=int(input_shape[2]),
        max_label_length=0,
        format="keras",
    )


def load_bundle(path: str | Path, backend: str = "jax") -> ModelBundle:
    """Load a training bundle (dir or model.json) or a legacy .keras file."""
    path = Path(path)
    if path.suffix == ".keras":
        return _load_legacy_keras(path, backend)

    model_json = path / "model.json" if path.is_dir() else path
    meta = json.loads(model_json.read_text(encoding="utf-8"))
    if meta.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unsupported bundle format: {meta.get('format')!r}")

    os.environ["KERAS_BACKEND"] = backend
    import keras

    model = keras.saving.deserialize_keras_object(meta["config"])
    _assign_weights(model, meta, model_json.parent / "weights.npz")
    return ModelBundle(
        model=model,
        vocabulary=list(meta["vocabulary"]),
        blank_index=int(meta["blank_index"]),
        unk_index=int(meta.get("unk_index", meta["blank_index"] - 1)),
        image_width=int(meta["image_width"]),
        image_height=int(meta["image_height"]),
        max_label_length=int(meta.get("max_label_length", 0)),
        format="bundle",
    )
