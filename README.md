# Nepali Banknote Scanner

Offline verification and serial-number reader for Nepali banknotes. Give it a
photo of a Nepali banknote and it will:

- confirm that the image really is a Nepali banknote (foreign notes and
  non-banknote photos are rejected);
- tell the front and back sides apart, and ask you to **turn around** when the
  back side is scanned;
- read the six-digit Devanagari serial number printed on the front corners and
  convert it to English digits, preserving leading zeroes (`०७०८०२` → `070802`);
- return a clear action, a human-readable message, confidence values, and an
  optional annotated preview image.

Everything runs **locally and offline** once the Python environment and the
three model checkpoints are in place. No image ever leaves the machine.

The complete evaluation report — test protocol, per-image score tables, model
validation scores, failure analysis and exact commands to reproduce every
number — is in **[RESULTS.md](RESULTS.md)**.

The repository contains the complete pipeline — model inference, a local web
UI and JSON API, a CLI, the data preparation scripts, and the training and
evaluation code for all three models (note classifier, YOLO digit detector and
glyph CNN).

---

## How it works

```
image ──► segment & rectify ──► note classifier (EfficientNet-B0, 4 classes, rotation-invariant + TTA)
                                     │
              ┌──────────────────────┼─────────────────────────┐
              ▼                      ▼                         ▼
        nepali_front             nepali_back           other_banknote / not_note
              │                      │                         │
   read 6-digit serial        "Turn around" message        reject with reason
              │
              ▼
  4 strip views (bottom/top x 0°/180°) at 1280×224
              │
   YOLO11s digit detector (10 Devanagari digit classes)
              │
   glyph CNN verification (64×64 crops)
              │
   group 6 same-baseline digits (both corners preferred, one corner accepted)
              │
   confidence ≥ 0.62 → serial, else "unreadable" (never a guess)
```

| Stage | Model / method | Details |
| --- | --- | --- |
| Localisation | Classical CV (`geometry.py`) | Largest banknote-shaped quadrilateral from edge/saturation masks, perspective-warped to a flat rectangle. Falls back to the trimmed frame when no quad is found, or when the region outside the candidate quad is still note texture (i.e. the input is already a tight crop, so an inner quad must not cut off the serial corners). |
| Note verification | EfficientNet-B0 (`note_classifier.pt`) | 4 classes: `nepali_front`, `nepali_back`, `other_banknote`, `not_note`. Trained with random 90° turns; inference averages full-note and center-crop views, each at 0° and 180° (4-view TTA). |
| Serial detection | YOLO11s (`digit_detector.pt`) | 10 classes, one per Devanagari digit `०`–`९`; run on four 1280×224 strip views of each front note. |
| Glyph verification | Small 4-block CNN (`digit_classifier.pt`) | Classifies 64×64 crops around every detected box; a confident CNN correction overrides a visually confusable detector label, and detector/CNN agreement raises the digit confidence. |
| Grouping | Pure Python (`serial_reader.py`) | Only six-digit groups with consistent height, baseline and spacing are accepted; identical readings at both bottom corners earn a confidence bonus, while single-corner reads are accepted at a discount. |

### Why four strip views?

Nepali serials are printed at the bottom-left and bottom-right corners, rotated
180° relative to the note face. Depending on how the note lies in the photo (and
on the series — some new Rs 1000 notes have the serials rotated), the upright
serial may appear in the bottom or top band of the rectified image. Evaluating
the bottom and top bands at 0° and 180° covers every orientation without
guessing.

### Guarantees

- A serial is **always exactly six digits**; 2/4/8-digit numbers are never
  reported and leading zeroes are preserved (`०१२३४५` → `012345`, never `12345`).
- If the evidence is weak or ambiguous, the result is `"status": "unreadable"`
  with `action: "retake"` instead of a guessed serial.
- NRB specimen notes (serial `000000`) are classified by side but are not used
  as serial ground truth.

---

## Installation

**Requirements**

- Python 3.11 or newer (developed and tested on Python 3.13, Windows 11).
- Windows, Linux or macOS. An NVIDIA GPU is optional (CUDA 12.8 wheels were
  tested with an RTX 5050 Laptop, 8 GB VRAM); CPU inference works but is
  noticeably slower.
- ~6 GB disk for the Python environment, PyTorch and the model checkpoints.

```powershell
git clone <this-repository-url>
cd nepali-banknote-symbol-extractor

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# Runtime + web UI
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# PyTorch: for CUDA use the matching index URL, e.g.
#   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
# otherwise the default PyPI wheels use the CPU.
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt

# Install this package (adds the `nepali-banknote-scanner` command)
.\.venv\Scripts\python.exe -m pip install -e .
```

For development and tests use `requirements-dev.txt` instead of
`requirements-ml.txt` (it includes `pytest` and `httpx`).

On Linux/macOS replace `.\.venv\Scripts\python.exe` with
`.venv/bin/python`.

### Model checkpoints

The application loads three local checkpoints from `models/checkpoints/`:

| File | Used for | Approx. size |
| --- | --- | --- |
| `note_classifier.pt` | Nepali front/back verification | 16 MB |
| `digit_detector.pt` | YOLO11s Devanagari digit detector | ~19 MB |
| `digit_classifier.pt` | Glyph CNN verifier | 3.5 MB |

Checkpoints are not stored in git (`models/checkpoints/*` is ignored). Put the
three trained checkpoints into `models/checkpoints/` — train them yourself with
the commands in [Training](#training), or copy them from another machine. To
keep checkpoints somewhere else, set `NBS_MODELS_DIR` to that directory.

Verify the setup:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\environment_report.py
```

---

## Usage

### Command line

After `pip install -e .`:

```powershell
# Human-readable result
nepali-banknote-scanner scan data\cropped_raw\100_380620.jpg

# Full JSON + annotated preview saved next to the image
nepali-banknote-scanner scan data\cropped_raw\100_380620.jpg --json --annotated-dir artifacts\scans

# Several images at once
nepali-banknote-scanner scan data\cropped_raw\100_380620.jpg data\cropped_raw\500_670705.jpg
```

Without installing the package, use `python -m nepali_banknote_scanner` with the
same arguments. Useful flags for `scan`:

| Flag | Meaning |
| --- | --- |
| `--json` | Print the complete JSON response (same schema as the API). |
| `--annotated-dir DIR` | Save an annotated JPEG preview for each image. |
| `--device auto\|cpu\|cuda` | Override automatic device selection. |
| `--accept-threshold 0.5` | Minimum classifier confidence for accepting a note. |

### Local web app

```powershell
nepali-banknote-scanner serve --host 127.0.0.1 --port 8000
# or: .\.venv\Scripts\python.exe -m uvicorn nepali_banknote_scanner.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. The page is self-contained (no CDN or internet
requests), supports drag-and-drop, file browse and a phone camera input, and
shows the verdict, serial in both scripts with a copy button, confidence and
the annotated note. Interactive API docs are at `/docs`.

### JSON API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | The offline web UI. |
| `GET` | `/health`, `/api/health` | Model readiness, device and version. |
| `POST` | `/scan`, `/api/scan` | Scan one uploaded image (multipart field `image`). Optional query `include_annotated=true`. |

Accepted formats: JPEG, PNG, WEBP, BMP, up to 15 MB. Errors return `415`
(unsupported type), `413` (too large), `422` (unreadable/empty image) or `503`
(missing model checkpoint).

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/scan?include_annotated=true" `
  -F "image=@data\cropped_raw\100_380620.jpg"
```

Example response (shortened):

```json
{
  "filename": "100_380620.jpg",
  "is_nepali_banknote": true,
  "banknote_type": "nepali_front",
  "side": "front",
  "action": "read_serial",
  "message": "Nepali banknote front detected. Serial number: 380620 (३८०६२०). Confirmed on both corners.",
  "serial": {
    "status": "ok",
    "valid": true,
    "devanagari": "३८०६२०",
    "english": "380620",
    "confidence": 0.94,
    "corners": "both",
    "view": "bottom_upright",
    "candidates": []
  },
  "classification": {
    "label": "nepali_front",
    "confidence": 0.9462,
    "probabilities": {
      "nepali_front": 0.9462,
      "nepali_back": 0.0169,
      "other_banknote": 0.0226,
      "not_note": 0.0143
    },
    "accepted": true
  },
  "detection": { "method": "full-frame", "quad_score": 0.0, "detected_note": false, "rectified_size": [719, 353] },
  "image": { "width": 719, "height": 353 },
  "elapsed_ms": 3444.0
}
```

### Actions and messages

| `action` | `side` | When | Message (summary) |
| --- | --- | --- | --- |
| `read_serial` | `front` | Front verified, six-digit serial read above threshold. | “Nepali banknote front detected. Serial number: …” plus “Confirmed on both corners.” or “Read from one corner.” |
| `turn_around` | `back` | Back of a Nepali note verified. | “Turn around - this is the back side of a Nepali banknote. Flip the note to the front to read the 6-digit serial number.” |
| `retake` | `front` | Front verified but no reliable six-digit serial. | “Nepali banknote front detected, but the 6-digit serial number could not be read reliably. Retake the photo…” |
| `reject` | `null` | Foreign banknote or non-banknote image. | “This looks like a banknote, but it is not a Nepali banknote…” or “No Nepali banknote detected in this image…” |

`banknote_type` is one of `nepali_front`, `nepali_back`, `other_banknote`,
`not_note` (or `nepali_uncertain` when the note is rejected but Nepali
probability is ≥ 0.5).

### Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `NBS_MODELS_DIR` | `models/checkpoints` | Directory searched for the three checkpoints. |
| `NBS_DEVICE` | `auto` | `auto`, `cpu` or `cuda`. `auto` uses CUDA when available. |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins for the API. |

---

## Training

The full, reproducible pipeline is:

```
HF parquet ─► extract/rectify/SIFT pseudo-labels ─► train note classifier
real crops + foreign notes + Imagenette + NRB specimens ─┘

fonts + real guilloche backgrounds ─► synthetic serial strips
                                            │
                    YOLO11s detector ◄──────┤
                    glyph CNN ◄─────────────┘
                            │
      mine verified real strips/glyphs from cropped_raw train notes
                            │
          fine-tune detector + glyph CNN on synthetic + real
                            │
                 evaluate on frozen held-out split
```

### 1. Prepare the data

See [`data/README.md`](data/README.md) for provenance, licenses, directory
layout and the data preparation commands (`extract_hf_dataset.py`,
`prepare_hf_dataset.py`, `build_synthetic_digit_data.py`,
`extract_digit_glyphs.py`). The main generated inputs are:

- `data/generated/hf_prep.jsonl` — 8,000 HF images, 6,948 unique MD5s;
  3,271 front / 2,080 back / 2,649 ambiguous (excluded) after SIFT matching
  against real crops and NRB references.
- `data/generated/digit_strips_synth/` — 2,800 train / 300 val synthetic
  1280×224 digit strips (10 Devanagari digit classes) rendered from 13
  Devanagari fonts over real note textures with realistic serial sizes,
  horizontal condensation, letterpress stroke thinning, low-resolution capture
  simulation, blur, noise, distractors, and JPEG compression.
- `data/generated/digit_glyphs_synth.npz` — 7,824 64×64 glyph crops extracted
  from the synthetic training strips.
- `data/splits/real_split.json` — frozen 42 train / 13 test split of
  `data/cropped_raw/`.

### 2. Note classifier (front/back/foreign/non-note)

```powershell
.\.venv\Scripts\python.exe scripts\train_note_classifier.py `
  --epochs 6 --batch-size 32 --workers 2
```

This trains EfficientNet-B0 on HuggingFace pseudo-labelled fronts/backs, real
`cropped_raw` training fronts, Wikimedia foreign banknotes, Imagenette photos,
Nepali coins, and the 35 official NRB specimen images (repeated 10×).
Augmentations include random 90° turns, crops, colour jitter, blur, sharpness
and random erasing. Best checkpoints go to `models/checkpoints/note_classifier.pt`
and history to `artifacts/train_note_classifier_history.json`.

Optional specimen-watermark robustness fine-tune (diagonal red `SPECIMEN` /
`SAMPLE` / `NRB` overlays):

```powershell
.\.venv\Scripts\python.exe scripts\train_note_classifier.py `
  --epochs 3 --batch-size 32 --workers 2 --lr 0.00015 --specimen-aug 0.3 `
  --init models\checkpoints\note_classifier.pt `
  --out models\checkpoints\note_classifier_ft.pt `
  --history artifacts\train_note_classifier_ft_history.json
```

Copy the best checkpoint to `models/checkpoints/note_classifier.pt`.

### 3. YOLO11s digit detector (synthetic strips)

Place the pretrained `yolo11s.pt` in the repository root (Ultralytics
automatically downloads it if missing; offline runs need it present).

```powershell
.\.venv\Scripts\python.exe scripts\train_digit_detector.py `
  --data data\generated\digit_strips_synth\data.yaml `
  --epochs 18 --batch 8 --workers 0 --cache none
```

`--workers 0` avoids Windows shared-memory paging errors on low-RAM machines.
Output: `models/checkpoints/digit_detector.pt`, metrics in
`artifacts/digit_detector_metrics.json`, run directory
`models/runs/digit_detector/`.

### 4. Mine real serial strips and glyphs

```powershell
.\.venv\Scripts\python.exe scripts\build_real_digit_data.py `
  --detector models\checkpoints\digit_detector.pt --device 0
```

This runs the detector on the four strip views of every `cropped_raw` train /
val note, keeps only six-digit windows whose geometry is serial-like and whose
decoded digits match the filename ground truth (≤ 2 mismatches), and writes:

- `data/generated/digit_strips_real/` — real fine-tuning strips (train/val),
  with labels re-derived from the verified ground truth;
- `data/generated/digit_strips_real_holdout/` — the 13 test notes, never used
  for training;
- `data/generated/digit_glyphs_real.npz` and `digit_glyphs_real_val.npz` —
  verified glyph crops for the CNN;
- `data/generated/digit_strips_real/manifest.jsonl` and annotated previews in
  `artifacts/real_labeled_strips/`.

Inspect the previews before fine-tuning.

### 5. Train with real data: detector fine-tune and glyph CNN

```powershell
# Merge synthetic + real strips into one YOLO dataset.  Mine the small real
# set a few times so it is not drowned out by the synthetic strips.
.\.venv\Scripts\python.exe scripts\merge_digit_datasets.py `
  --datasets data\generated\digit_strips_synth data\generated\digit_strips_real `
  --oversample digit_strips_real=6 `
  --out data\generated\digit_strips_combined

# Fine-tune the detector (initialise from the synthetic checkpoint)
.\.venv\Scripts\python.exe scripts\train_digit_detector.py `
  --data data\generated\digit_strips_combined\data.yaml `
  --epochs 10 --batch 16 --workers 0 --cache none --lr0 0.0006 `
  --model models\checkpoints\digit_detector.pt `
  --name digit_detector_real --out models\checkpoints\digit_detector_ft.pt

# After checking the validation metrics, promote the fine-tuned checkpoint
Copy-Item models\checkpoints\digit_detector.pt models\checkpoints\digit_detector_synth_backup.pt
Copy-Item models\checkpoints\digit_detector_ft.pt models\checkpoints\digit_detector.pt

# Train the glyph CNN from scratch on synthetic glyphs + verified real glyphs
.\.venv\Scripts\python.exe scripts\train_digit_classifier.py `
  --real-npz data\generated\digit_glyphs_real.npz --real-weight 3 `
  --epochs 16 --out models\checkpoints\digit_classifier_new.pt
```

`--batch 16` keeps the combined-dataset fine-tune comfortably within 8 GB of
VRAM; on a smaller GPU lower it to 8.  The glyph CNN consumes 64×64 crops and
needs very little memory; its validation accuracy is reported on the synthetic
held-out glyph split (`artifacts/train_digit_classifier_history_v2.json`), and
`data/generated/digit_glyphs_real_val.npz` can be used for a real-glyph check.

### 6. Evaluate

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_pipeline.py `
  --modes notes nrb foreign imagenette hf `
  --out artifacts\evaluation.json --annotated-dir artifacts\eval_scans
```

Modes:

| Mode | What it measures |
| --- | --- |
| `notes` | End-to-end serial accuracy on the 13 held-out `cropped_raw` test notes (ground truth from filename), including corner agreement and confidence. |
| `notes-all` | Diagnostic run over all 55 cropped notes (includes training notes). |
| `nrb` | Side classification of the 8 official NRB specimen fronts/backs. |
| `foreign` | False-accept rate on 175 Wikimedia foreign banknotes. |
| `hf` | Front/back accuracy on the held-out HuggingFace split (noisy SIFT labels). |
| `imagenette` | False-accept rate on non-banknote photos. |
| `raw` | End-to-end run on the 55 camera/gallery captures in `data/raw/images` (no serial ground truth). |

---

## Results

The numbers below come from `scripts/evaluate_pipeline.py` using the
checkpoints in `models/checkpoints/` on the frozen split and external test
sets (RTX 5050 Laptop, CUDA).  The 13 held-out real notes were never used for
training or checkpoint selection and are scanned only for evaluation.

The test protocol, per-image results, all failure cases and the commands used
to produce these scores are documented in **[RESULTS.md](RESULTS.md)**.

### End-to-end pipeline

| Evaluation | Test set | Result |
| --- | --- | --- |
| Serial reading | 13 held-out `cropped_raw` notes (`data/splits/real_split.json`) | **11/13 exact** (84.6% accuracy, 91.7% precision over the 12 reported serials). 5 confirmed on both corners, 1 unreadable, 1 misread (`5_770216`: `७७०२१६` reported as `७७०८१६`). |
| Leading zeroes | held-out Rs 1000 note `1000_070802.jpg` | `070802` returned as-is (not `70802`) |
| Serial reading (diagnostic) | all 55 `cropped_raw` notes | 45/55 exact (81.8%), 6 wrong, 4 unreadable |
| Note side | 8 official NRB specimen fronts/backs | 8/8 (100%) |
| Foreign banknotes | 175 Wikimedia foreign notes | 0/175 accepted (0.0% false-accept rate) |
| Non-banknote photos | 150 Imagenette validation photos | 0/150 accepted (0.0% false-accept rate) |
| HF front/back | 120 held-out rectified HF images (60 per class, noisy SIFT labels) | 99.2% (front recall 98.3%, back recall 100%) |
| Camera/gallery photos (diagnostic) | 55 `data/raw/images` captures (no serial GT) | 55/55 accepted as Nepali fronts; 53 read a 6-digit serial, 2 returned `retake` |

Mean end-to-end latency on the held-out notes was ~1.05 s per image after model
loading.  The single wrong serial is the digit २ misread as ८; the unreadable
note (`50_660428`) had a correct reading below the confidence threshold and is
returned as `retake` rather than guessed.

### Model validation

| Model (`models/checkpoints/`) | Validation set | Metrics |
| --- | --- | --- |
| Note classifier (`note_classifier.pt`) | held-out notes, NRB specimens, foreign notes, Imagenette, HF split | see end-to-end table above |
| Digit detector (`digit_detector.pt`, fine-tuned on synthetic + real strips) | combined val (317 strips: synthetic + mined real) | precision 0.974, recall 0.982, mAP50 0.982, mAP50-95 0.897 |
| | synthetic val (300 strips) | mAP50 0.997, mAP50-95 0.909 |
| Glyph CNN (`digit_classifier.pt`, trained on synthetic + verified real glyphs) | synthetic glyph val (625 crops) | 98.4% (615/625) |
| | mined real-glyph val (84 crops from 6 internal validation notes in the training pool, not the held-out test) | 97.6% (82/84; both errors २→८) |

The detector was initialised from the synthetic-strip checkpoint and fine-tuned
for 10 epochs on the merged dataset; its synthetic-strip accuracy is preserved
while real-strip detections become much more reliable (`6/13` → `11/13` exact
serials on the held-out notes with the same grouping and confidence logic).
The glyph CNN was retrained from scratch for 16 epochs on synthetic glyphs plus
verified real glyphs from the inner training split (repeated 3×). On the
internal real-glyph validation set the synthetic-v2 checkpoint already scored
82/84 (97.6%); the current checkpoint keeps 97.6% (82/84) and improves
real-glyph training accuracy from 92.6% (400/432) to 96.5% (417/432) and
synthetic-glyph validation from 97.6% to 98.4% (615/625). The older v1
checkpoint scored 84.5% (71/84) on the internal real-glyph validation set.

---

## Repository layout

```
src/nepali_banknote_scanner/
  pipeline.py        end-to-end scan, messages, annotated output
  classifier.py      EfficientNet-B0 note classifier + TTA
  serial_reader.py   YOLO digit detector, glyph CNN wrapper, grouping/voting
  digit_cnn.py       GlyphCNN architecture
  geometry.py        quad localisation, rectification, strip views
  devanagari.py      Devanagari ↔ ASCII digit conversion (6-digit serials)
  models.py          checkpoint paths and device selection
  api.py             FastAPI app (/ /health /scan /api/health /api/scan)
  cli.py             `nepali-banknote-scanner` CLI
  static/index.html  offline web UI (single file, no external assets)
scripts/
  extract_hf_dataset.py       parquet → images + manifest
  prepare_hf_dataset.py       rectify HF images + SIFT front/back pseudo-labels
  build_synthetic_digit_data.py  synthetic serial strips + glyph dataset
  extract_digit_glyphs.py     strip dataset → glyph NPZ
  train_note_classifier.py    EfficientNet-B0 training / fine-tuning
  train_digit_detector.py     YOLO11s training / fine-tuning
  train_digit_classifier.py   glyph CNN training / fine-tuning
  build_real_digit_data.py    mine verified real strips and glyphs
  merge_digit_datasets.py     merge synthetic + real YOLO datasets
  evaluate_pipeline.py        held-out / external evaluation
  crop_banknotes.py, download_external_web.py, inspect_dataset.py,
  environment_report.py       data utilities
data/                  datasets, splits and generated artifacts (see data/README.md)
models/                fonts, cached weights and checkpoints (ignored by git)
tests/                 pytest suite (Devanagari conversion, geometry, grouping,
                       pipeline, API)
artifacts/             training logs, metrics, evaluation reports, previews
```

---

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

38 tests cover Devanagari digit conversion and 6-digit validation, geometry and
strip views, serial grouping/voting/ambiguity rules, pipeline decisions
(front/back/foreign/non-note/unreadable/leading zeroes) and the FastAPI
endpoints.  The end-to-end evaluation command, per-image tables and failure
analysis are in [RESULTS.md](RESULTS.md).

---

## Limitations and responsible use

- This is an accessibility and record-keeping aid, **not** a counterfeit
  detector or a legal tender verification device. It verifies the visual
  *side* of a banknote, not its authenticity.
- Serial reading assumes the **whole front note is visible**, reasonably flat
  and evenly lit. Blur, glare, occlusion, extreme perspective or a serial
  outside the frame lead to `action: "retake"` rather than a guess.
- Only Nepali banknotes (Rs 5–1000, including specimen and recent series) are
  supported. Foreign notes are rejected on purpose.
- Specimen notes with `000000` are intended to be read as side information
  only; the pipeline never treats NRB specimens as serial ground truth.
- Confidence values are model outputs calibrated on the bundled data; treat
  readings below ~0.7 with care and prefer `corners: "both"` results.
- The model is trained mostly on Nepali notes from the bundled datasets and
  synthetic strips; novel series or unusual print variants may need
  fine-tuning.

---

## Data, licenses and attribution

- Code: Apache-2.0 (`LICENSE`).
- HuggingFace [`34data/nepali-currency-dataset`](https://huggingface.co/datasets/34data/nepali-currency-dataset).
- [Nepal Rastra Bank](https://www.nrb.org.np/) official specimen images.
- Wikimedia Commons foreign banknotes and coins (per-file licenses and authors
  recorded in `data/external/web/manifest.json`).
- [Imagenette](https://github.com/fastai/imagenette) (Apache-2.0).
- Devanagari fonts in `models/fonts/` under their open font licenses.

See [`data/README.md`](data/README.md) for the full data table and the split /
leakage policy.

---

## Contributing

Contributions are welcome — especially more real note photos (front and back,
varied lighting/series), evaluation data, and fixes for edge cases.

1. Fork the repository and create a branch:
   `git checkout -b feature/my-change`.
2. Set up the dev environment (`requirements-dev.txt` + `pip install -e .`).
3. Keep train/test data separated: never train on the 13 notes in
   `data/splits/real_split.json`, and do not commit large datasets, model
   checkpoints or generated `artifacts/` (they are ignored).
4. Add or update tests under `tests/` and run
   `.\.venv\Scripts\python.exe -m pytest -q`.
5. If you change models, rerun `scripts/evaluate_pipeline.py` on all modes and
   include the updated metrics in your pull request description.
6. Open a pull request describing the change, the data used, and the metrics
   before/after.

Please report bugs with: the command or request, the full JSON output (redact
sensitive images if needed), `scripts/environment_report.py` output, and a
short description of the input image (front/back, lighting, orientation).
