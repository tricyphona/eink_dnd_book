# OCR service

Standalone HTTP service that recognizes handwritten characters in images. It wraps
the Keras CTC model from the **eik_character_sheet** project
(`ocr/read_predict_image.py` + `ocr/training.py`) without copying its architecture.
It also includes a **retraining tool** (`scripts/train.py`) so the model can be
improved — and later extended beyond digits — without the original TF code.

## Runtime: Python 3.15, no TensorFlow, no h5py

- TensorFlow has no Python 3.15 wheels, so the service uses **Keras 3 with the JAX
  backend** (`KERAS_BACKEND=jax`; `torch` also works via `--backend torch`).
- h5py has no Python 3.15 wheels either, and Keras only needs it to *read* `.keras`
  weight files. Legacy `.keras` files are read directly with **pyfive**
  (pure-Python HDF5) and weights are assigned by matching shapes
  (`ocr_service/weights.py`). Newly trained models use the bundle format below,
  which needs neither h5py nor pyfive.
- Preprocessing (trim/split, resize, padding, orientation) is ported from the
  original project to PIL/numpy, so no TF ops are needed.

## Weights: bundles and legacy .keras files

The service loads two formats via `--model-path` (env `OCR_MODEL_PATH`):

- **Bundle directory** (produced by `scripts/train.py`): `model.json` (architecture
  + vocabulary + metadata) and `weights.npz` (weight arrays). Carries its own
  vocabulary and blank index, so retrained models with different characters work
  with no code changes.
- **Legacy `.keras` file**: use the **inference** model
  `detect_numbers_prediction.keras` (standard layers only). Do **not** use
  `detect_numbers_model.keras` — that is the original training model and contains
  a custom `CTCLayer` that cannot load standalone. Legacy files default to the
  original digits vocabulary (`+`, `-`, `0`-`9`, blank index 13); a
  `<name>.vocab.json` sidecar overrides it.

Default location: `artifacts/ocr/model/` (gitignored) — a bundle directory
(`model.json` + `weights.npz`). To promote a new training run, copy its
`model.json` and `weights.npz` over this directory (local default) and over the
shared-drive copy (see "Data locations" below). The legacy
`artifacts/ocr/detect_numbers_prediction.keras` remains available via
`--model-path` for comparison.

## Data locations (shared drive)

Git-ignored data lives on a drive shared between Windows and Ubuntu (same
machine), so both OSes work with the same files:

- Training data: `<drive>/eink_dnd_book/ocr_data/` — the `single_number_*`
  dataset directories. Windows: `V:/eink_dnd_book/ocr_data`. Ubuntu: the same
  path under the drive's mount point, e.g.
  `/media/<user>/<label>/eink_dnd_book/ocr_data`.
- Shared model bundle: `<drive>/eink_dnd_book/ocr_model/` (`model.json` +
  `weights.npz`), promoted from training runs.

No path is hardcoded: everything comes from CLI flags or env vars
(`OCR_MODEL_PATH`, `OCR_SAMPLES_DIR`, `OCR_COLLECT_DIR`), so each OS just passes
its own mount point. To use the shared model instead of the local default:
`--model-path V:/eink_dnd_book/ocr_model` on Windows, or
`OCR_MODEL_PATH=/media/<user>/<label>/eink_dnd_book/ocr_model` on Ubuntu.

## Install and run

```bash
cd services/ocr
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows; use bin/ on Linux
.venv/Scripts/python -m ocr_service --port 8731
```

## API

- `GET /health` → `{"status": "ok", "recognizer": "KerasRecognizer", "collect_dir": null}`
- `POST /recognize` — image as raw body (BMP/PNG/JPEG) or multipart field `file`:

```bash
curl -X POST http://127.0.0.1:8731/recognize --data-binary @capture.bmp
curl -X POST http://127.0.0.1:8731/recognize -F "file=@capture.bmp"
```

Response:

```json
{
  "text": "-12",
  "segments": [
    {"index": 0, "char": "-", "confidence": 0.93},
    {"index": 1, "char": "1", "confidence": 0.91},
    {"index": 2, "char": "2", "confidence": 0.95}
  ]
}
```

Errors: `400` no/corrupt image data, `422` image contains no ink.

## Collect mode: deliberate training-data capture

The original project wrote `{i}.bmp` files and `unknown/` copies to disk on every
prediction call — accidentally, but the *intent* (collect real images to improve
training data) was good. Collect mode restores that intentionally and opt-in:

```bash
.venv/Scripts/python -m ocr_service --collect-dir ../../artifacts/ocr/collected
# or: OCR_COLLECT_DIR=... .venv/Scripts/python -m ocr_service
```

Every request image is saved as `img_<predicted>_<timestamp>.<ext>` plus a `.json`
sidecar (predicted text, mean confidence). Images with no ink are saved as
`img_unknown_<timestamp>.<ext>`. The files are immediately trainer-compatible:
review them, rename mislabeled ones (the label is the filename), delete the rest,
and retrain. Inference is unaffected — collection happens after the response is
computed and never blocks the input loop.

## Retraining

```bash
.venv/Scripts/python scripts/train.py \
  --data V:/eink_dnd_book/ocr_data/single_number_train_data \
  --val-data V:/eink_dnd_book/ocr_data/single_number_eval_data \
  --test-data V:/eink_dnd_book/ocr_data/single_number_test_data \
  --out-dir ../../artifacts/ocr/runs/myrun --epochs 50
```

- Data directories contain `img_<label>_<index>.<ext>` files (multi-char labels
  like `img_-10_0.bmp` work). Without `--val-data`, 15% of the training data is
  held out for validation.
- The **vocabulary is derived from the training labels** (sorted character set),
  so extending to letters for a future search feature needs no code changes —
  just label collected images with letters and retrain.
- Class layout: indices `0..V-1` characters, `V` = [UNK]/pad, `V+1` = CTC blank
  (always last). This matches the original models, so old checkpoints stay
  comparable.
- The trainer is a port of the original `training.py` with deliberate fixes:
  numpy `LabelEncoder` instead of TF-only `StringLookup`, true label lengths
  fed to `ctc_loss` (the original passed padded widths), and logits (not
  softmax outputs) into the loss. Architecture matches the original's current
  3-conv training code; the older 2-conv `detect_numbers_prediction.keras`
  remains loadable for comparison.
- Useful flags: `--epochs`, `--batch-size`, `--lstm-units 128 64`,
  `--max-train-samples N` (random subset, for quick smoke runs), `--seed`.

After training, point the service at the bundle:

```bash
.venv/Scripts/python -m ocr_service --model-path ../../artifacts/ocr/runs/myrun
```

## Tests

```bash
cd services/ocr
.venv/Scripts/python -m pytest tests            # unit + API + training smoke tests
OCR_SAMPLES_DIR=V:/eink_dnd_book/ocr_data/single_number_test_data \
  .venv/Scripts/python -m pytest tests          # including the real-model test
```

## Accuracy validation

```bash
.venv/Scripts/python scripts/validate.py \
  --samples-dir V:/eink_dnd_book/ocr_data/single_number_test_data
.venv/Scripts/python scripts/validate.py --samples-dir ... --model-path <bundle-or-keras>
.venv/Scripts/python scripts/validate.py --samples-dir ... --sweep
```

Samples are expected as `img_<label>_<index>.<ext>`. By default the vocabulary and
blank index come from the loaded model (bundle metadata or legacy defaults);
`--sweep` tries the legacy vocabulary/blank-index variants instead.

Known baselines (exact-match per image, through this service):

- Legacy `detect_numbers_prediction.keras` (trained with the original buggy
  `training.py`): 58.0% on `single_number_test_data`, 76.3% on `all_single_numbers`.
- Retrained with the fixed trainer (`artifacts/ocr/runs/full-01`, 100 epochs):
  100% on `single_number_test_data` and `single_number_eval_data`, 99.7% on
  `single_number_train_data` and `all_single_numbers`, 91-95% on the multi-char
  datasets (`evaluate_data`, `training_data`) it was never trained on. The only
  residual single-char error is a rare CTC double-strike (`1` read as `11`,
  ~0.3%).
