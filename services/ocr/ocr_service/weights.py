"""Load Keras .weights.h5 files without h5py, using the pure-Python pyfive reader.

Keras 3 stores weights inside .keras archives as model.weights.h5 (HDF5). h5py has
no Python 3.15 wheels, so this module reads the HDF5 directly with pyfive and
assigns the arrays to the deserialized model by matching weight-shape sequences.
Every layer must match exactly one h5 group; anything unmatched is an error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class WeightLoadError(RuntimeError):
    """Raised when h5 weights cannot be matched to the model's layers."""


def _read_dataset(dataset) -> np.ndarray:
    # np.array(...) forces a copy: pyfive datasets can be memory-mapped, and the
    # mapping would keep the h5 file locked on Windows after the file is closed.
    for getter in (lambda: dataset[()], lambda: dataset[:], lambda: dataset.value):
        try:
            return np.array(getter(), dtype=np.float32)
        except Exception:
            continue
    raise WeightLoadError("could not read h5 dataset")


def _read_vars(vars_group) -> list[np.ndarray]:
    datasets = [(int(name), vars_group[name]) for name in vars_group]
    return [_read_dataset(ds) for _, ds in sorted(datasets)]


def _layer_arrays(group) -> list[np.ndarray]:
    """Read all weight arrays of an h5 layer group in Keras weight order.

    Bidirectional layers store forward_layer and backward_layer subgroups;
    Keras expects forward weights before backward weights.
    """
    keys = list(group.keys())
    ordered = [k for k in ("forward_layer", "backward_layer") if k in keys]
    ordered += sorted(k for k in keys if k not in ("forward_layer", "backward_layer", "vars"))
    arrays: list[np.ndarray] = []
    if "vars" in keys:
        arrays.extend(_read_vars(group["vars"]))
    for key in ordered:
        arrays.extend(_layer_arrays(group[key]))
    return arrays


def load_weights_into_model(model, h5_path: str | Path) -> None:
    """Assign h5 weight arrays to the model's layers, matched by shape sequence."""
    import pyfive

    with pyfive.File(str(h5_path), "r") as h5:
        layers_group = h5["layers"]
        available = {}
        for name in layers_group:
            arrays = _layer_arrays(layers_group[name])
            if arrays:  # skip weight-less layers (dropout, pooling, reshape, ...)
                available[name] = arrays

    remaining = dict(available)
    for layer in model.layers:
        if not layer.weights:
            continue
        expected = [tuple(w.shape) for w in layer.weights]
        match = next(
            (
                name
                for name, arrays in remaining.items()
                if [tuple(a.shape) for a in arrays] == expected
            ),
            None,
        )
        if match is None:
            raise WeightLoadError(
                f"no h5 group matches layer {layer.name!r} with weight shapes {expected}"
            )
        layer.set_weights(remaining.pop(match))
    if remaining:
        raise WeightLoadError(f"unmatched h5 groups: {sorted(remaining)}")
