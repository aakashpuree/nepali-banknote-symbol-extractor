# Test results and evaluation report

This page documents **how the scanner is tested** and **what it scored**.
Everything reported here was produced locally and offline from the checkpoints
in `models/checkpoints/` (not tracked in git) on the frozen evaluation sets.

- Evaluation run commit: `41bd6e81` (merged into `main` as `5c15fa03`)
- Machine: Windows 11, Python 3.13, PyTorch 2.11.0+cu128, NVIDIA RTX 5050 Laptop (8 GB VRAM)
- Test command: `scripts/evaluate_pipeline.py`
- Unit tests: **38 passed** (`pytest -q`)

---

## Headline scores

| Area | Test set | Score |
| --- | --- | --- |
| Serial reading | 13 held-out Nepali note fronts (frozen real split) | **11 / 13 exact** (84.6% accuracy, 91.7% precision over 12 reported serials) |
| Note side check | 8 official NRB specimen fronts/backs | **8 / 8** (100%) |
| Foreign banknote rejection | 175 Wikimedia foreign notes | **175 / 175 rejected** (0 false accepts) |
| Non-banknote rejection | 150 Imagenette validation photos | **150 / 150 rejected** (0 false accepts) |
| HF front/back labels | 120 held-out rectified images, 60 per side | **119 / 120** (99.2%) |
| Whole dataset diagnostic | all 55 `cropped_raw` notes (includes training notes) | 45 / 55 exact (81.8%) |
| Camera/gallery diagnostic | 55 `data/raw/images` captures, no serial ground truth | 55 / 55 Nepali fronts, 53 serials read |

The one wrong serial is `5_770216`: the 4th digit `२` was read as `८`
(`७७०२१६` → `७७०८१६`).  The one unreadable held-out note is `50_660428`: its
reading fell below the confidence threshold and the pipeline returned
`action: "retake"` instead of guessing.

---

## How the tests were run

The main evaluation command:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_pipeline.py `
  --modes notes nrb foreign imagenette hf `
  --out artifacts\eval_report.json --annotated-dir artifacts\eval_annotated
```

Diagnostic runs:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_pipeline.py `
  --modes notes-all raw --out artifacts\eval_report_extra.json
```

How each mode is scored:

| Mode | Input | Ground truth | What is measured |
| --- | --- | --- | --- |
| `notes` | 13 held-out notes from `data/splits/real_split.json` | 6-digit serial in the filename | End-to-end exact 6-digit match, precision, wrong guesses, corner agreement |
| `notes-all` | all 55 `data/cropped_raw/*.jpg` | filename serial | Diagnostic only — 42 of these notes were used for training/validation |
| `nrb` | 8 official NRB specimen scans in `data/external/nrb_official/` | filename front/back | Side classification; specimens have `000000` serials and are never serial ground truth |
| `foreign` | 175 Wikimedia foreign banknote photos | must be rejected | False-accept rate and predicted label counts |
| `imagenette` | 150 random Imagenette validation photos (seed 5) | must be rejected | False-accept rate and predicted label counts |
| `hf` | 120 held-out HuggingFace rectified images (60 front / 60 back, hash split) | noisy SIFT pseudo-labels | Front/back accuracy |
| `raw` | 55 camera/gallery captures in `data/raw/images/` | no serial ground truth | Accepted side / action counts |

Pipeline decision rules used in evaluation:

- A note is accepted when the note classifier's top class is `nepali_front` or
  `nepali_back` and its confidence is **≥ 0.50**.
- A serial is reported only when six Devanagari digits form a valid
  single-baseline group and the final confidence is **≥ 0.62**.
- If a front's serial is below threshold, the result is `status: "unreadable"`
  / `action: "retake"` — the pipeline never falls back to a shorter or guessed
  serial.

The 13 held-out notes were never used for training or checkpoint selection;
they are scanned only by `scripts/evaluate_pipeline.py`.

---

## Held-out real note results (13 notes)

Set: `data/splits/real_split.json` test split (42 train / 13 test, seed 2026).
All 13 were accepted as `nepali_front`.

| Image | Ground truth | Returned | Confidence | Corners | Outcome |
| --- | --- | --- | ---: | --- | --- |
| `1000_070802.jpg` | `070802` | `070802` | 0.6798 | single | Exact (leading zero preserved) |
| `100_380620.jpg` | `380620` | `380620` | 0.9400 | both | Exact |
| `100_560615.jpg` | `560615` | `560615` | 0.9190 | both | Exact |
| `10_062106.jpg` | `062106` | `062106` | 0.9619 | both | Exact |
| `10_661127.jpg` | `661127` | `661127` | 0.9213 | both | Exact |
| `10_670510.jpg` | `670510` | `670510` | 0.7436 | single | Exact |
| `20_065815.jpg` | `065815` | `065815` | 0.7947 | single | Exact |
| `20_068317.jpg` | `068317` | `068317` | 0.9526 | both | Exact |
| `500_670705.jpg` | `670705` | `670705` | 0.7971 | single | Exact |
| `50_660428.jpg` | `660428` | — | 0.6038 (below 0.62) | single | **Unreadable** (retake, not guessed) |
| `5_150701.jpg` | `150701` | `150701` | 0.7955 | single | Exact |
| `5_350705.jpg` | `350705` | `350705` | 0.8065 | single | Exact |
| `5_770216.jpg` | `770216` | `770816` | 0.7176 | single | **Wrong digit** (`२` → `८`) |

Summary:

| Metric | Value |
| --- | ---: |
| Notes evaluated | 13 |
| Accepted as Nepali front | 13 / 13 |
| Exact serials | 11 / 13 (84.62%) |
| Reported serials | 12 |
| Serial precision | 11 / 12 (91.67%) |
| Wrong serials | 1 |
| Unreadable | 1 |
| Confirmed on both corners (correct) | 5 |
| Mean end-to-end time per note | 1.05 s |

The first note includes model loading time in this run; warmed-up per-note scans
are typically ~0.4–1.4 s.

---

## Note verification results

### NRB specimen fronts/backs (8/8)

| File | Expected | Predicted | Confidence | Pass |
| --- | --- | --- | ---: | --- |
| `2020_11_1000_note_front_img-1.png` | `nepali_front` | `nepali_front` | 0.9080 | Yes |
| `2020_11_1000_note_back_img-1.png` | `nepali_back` | `nepali_back` | 0.7558 | Yes |
| `2026_07_500_note_front_img.png` | `nepali_front` | `nepali_front` | 0.8442 | Yes |
| `2026_07_500_note_back_img.png` | `nepali_back` | `nepali_back` | 0.8590 | Yes |
| `2026_04_100_front_462026.png` | `nepali_front` | `nepali_front` | 0.7960 | Yes |
| `2026_04_100_back_462026.png` | `nepali_back` | `nepali_back` | 0.7742 | Yes |
| `2026_09_OBVERSE.png` | `nepali_front` | `nepali_front` | 0.8265 | Yes |
| `2026_09_REVERSE.png` | `nepali_back` | `nepali_back` | 0.6107 | Yes |

### Foreign banknotes (175 images)

| Outcome | Count |
| --- | ---: |
| Rejected as `other_banknote` | 172 |
| Rejected as `not_note` | 3 |
| Accepted as Nepali | 0 |
| False-accept rate | 0.0% |

### Non-banknote photos (150 Imagenette validation images)

| Outcome | Count |
| --- | ---: |
| Rejected as `not_note` | 150 |
| Accepted as Nepali | 0 |
| False-accept rate | 0.0% |

### HuggingFace front/back split (120 images)

| Expected side | Images | Correct | Recall |
| --- | ---: | ---: | ---: |
| `nepali_front` | 60 | 59 | 98.33% |
| `nepali_back` | 60 | 60 | 100.00% |
| **Overall** | **120** | **119** | **99.17%** |

The single error was `10_1898.jpg` (expected front, predicted back with 0.9124
confidence).  Ground truth in this set is a noisy SIFT pseudo-label, so this is
reported as an approximate generalisation check rather than a hand-verified
test set.

---

## Diagnostic runs

### All 55 `cropped_raw` notes

42 of these notes were used for training/validation, so this number is a
diagnostic sanity check for the whole local distribution, not a held-out score.

| Metric | Value |
| --- | ---: |
| Notes | 55 |
| Accepted as Nepali front | 55 / 55 |
| Exact serials | 45 / 55 (81.82%) |
| Serial precision | 45 / 51 (88.24%) |
| Wrong serials | 6 |
| Unreadable | 4 |
| Both-corner correct | 21 |
| Mean time per note | 0.73 s |

Non-exact notes:

| Image | Ground truth | Returned | Outcome |
| --- | --- | --- | --- |
| `100_014305.jpg` | `014305` | `018305` | Wrong digit |
| `100_671102.jpg` | `671102` | `671108` | Wrong digit |
| `10_203530.jpg` | `203530` | `065608` | Wrong reading |
| `10_302050.jpg` | `302050` | — | Unreadable |
| `10_740815.jpg` | `740815` | — | Unreadable (confidence 0.5597) |
| `10_770118.jpg` | `770118` | `770114` | Wrong digit |
| `20_080008.jpg` | `080008` | `080704` | Wrong reading |
| `50_551024.jpg` | `551024` | — | Unreadable |
| `50_660428.jpg` | `660428` | — | Unreadable (held-out note) |
| `5_770216.jpg` | `770216` | `770816` | Wrong digit (held-out note) |

### Camera/gallery captures (`data/raw/images`, 55 images)

There is no serial ground truth for the raw captures.

| Metric | Value |
| --- | ---: |
| Images | 55 |
| Accepted as `nepali_front` | 55 / 55 |
| Action `read_serial` | 53 |
| Action `retake` | 2 |
| Other labels / rejects | 0 |

The two retakes were gallery screenshots where the serial was not read above
the confidence threshold.

---

## Model validation scores

These are offline validation metrics for the three checkpoints, reported
separately from the end-to-end pipeline results above.

### YOLO11s Devanagari digit detector (`digit_detector.pt`)

| Validation set | Images | Box precision | Box recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined synthetic + real strips (`digit_strips_combined` val) | 317 | 0.9744 | 0.9821 | 0.9823 | 0.8967 |
| Synthetic-only strips (`digit_strips_synth` val) | 300 | 0.9969 | 0.9884 | 0.9971 | 0.9086 |

Training setup: YOLO11s detector trained on 2,800 synthetic strips for 18
epochs, then fine-tuned for 10 epochs on the merged dataset (synthetic strips
plus verified real strips oversampled 6×, 2,740 train / 317 val images).
The combined validation set is mostly synthetic, which is why its mAP is close
to the synthetic validation score.

Detector ablation on the 13 held-out notes, keeping the same grouping and
confidence logic:

| Checkpoint | Exact serials | Wrong | Unreadable |
| --- | ---: | ---: | ---: |
| Synthetic-only detector | 6 / 13 | 2 | 5 |
| Fine-tuned detector (current) | **11 / 13** | 1 | 1 |

### Glyph CNN (`digit_classifier.pt`)

| Validation set | Crops | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Synthetic glyph val split | 625 | 615 | 98.40% |
| Mined internal real-glyph val (`digit_glyphs_real_val.npz`, 84 crops from 6 validation notes inside the 42-note training pool — not the 13 held-out test notes) | 84 | 82 | 97.62% |

The two real-glyph errors were both true `२` predicted as `८`.  The CNN was
trained for 16 epochs on synthetic glyphs plus verified real glyphs from the
inner training split (repeated 3×).  On the internal real-glyph validation set
the synthetic-v2 checkpoint already scored 82/84 (97.62%); the current
checkpoint keeps 97.62% (82/84) while raising real-glyph training accuracy from
92.59% (400/432) to 96.53% (417/432) and synthetic-glyph validation accuracy
from 97.6% to 98.40% (615/625).  The older v1 checkpoint
(`digit_classifier_v1_backup.pt`) scored 84.52% (71/84) on the internal
real-glyph validation set.

### Note classifier (`note_classifier.pt`)

The note classifier is EfficientNet-B0 with four classes (`nepali_front`,
`nepali_back`, `other_banknote`, `not_note`) and 4-view TTA (full note and
centre crop, each at 0° and 180°).  Its end-to-end validation results are the
note-verification tables above: 13/13 accepted fronts on the held-out notes,
8/8 NRB specimens, 0/175 foreign false accepts, 0/150 Imagenette false accepts
and 119/120 HF front/back accuracy.  It was trained without the 13 held-out test
notes.

---

## Failure notes and limits

- **`5_770216` (held-out):** the detector and glyph CNN both read the genuine
  `२` as `८`; this is the only wrong serial in the held-out set.  The glyph style
  on this old-series note is not well represented in the training glyphs.
- **`50_660428` (held-out):** the best candidate was scored 0.6038, just below
  the 0.62 threshold; the pipeline correctly returned `retake` instead of a
  wrong serial.
- **NRB specimen notes:** they carry printed `000000` specimen serials and are
  used for front/back verification only, never as serial ground truth.
- **HF labels:** front/back ground truth is derived from SIFT matching, not
  manual annotation, so the 99.2% figure is approximate.
- **Raw photos:** no serial ground truth exists for the 55 raw captures, so only
  detection/action counts are reported there.

---

## Reproduce the checks

```powershell
# 1. Unit and integration tests
.\.venv\Scripts\python.exe -m pytest -q

# 2. End-to-end evaluation (writes JSON results and annotated previews)
.\.venv\Scripts\python.exe scripts\evaluate_pipeline.py `
  --modes notes nrb foreign imagenette hf `
  --out artifacts\eval_report.json --annotated-dir artifacts\eval_annotated

# 3. Optional diagnostics
.\.venv\Scripts\python.exe scripts\evaluate_pipeline.py `
  --modes notes-all raw --out artifacts\eval_report_extra.json
```

To create the checkpoints from scratch, follow the Training section of the root
[`README.md`](README.md); dataset provenance and the frozen split are described
in [`data/README.md`](data/README.md) and
[`data/splits/README.md`](data/splits/README.md).
