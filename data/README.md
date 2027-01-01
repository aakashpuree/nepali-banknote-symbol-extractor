# Dataset layout and provenance

All training and evaluation data lives under `data/`.  Large source images and
generated artifacts are **not** tracked in git; they can be re-downloaded or
regenerated with the scripts listed below.  Only small curated files (split
descriptions, annotation docs and `data/splits/real_split.json`) are committed;
download/generated manifests stay next to the local data.

| Path | Contents | Source | Tracked |
| --- | --- | --- | --- |
| `raw/images/` | 55 original JPEG captures supplied with the project (22 camera photos, 33 gallery images, unmodified). | Project dataset | No |
| `cropped_raw/` | 55 cropped front-side notes named `{denomination}_{6-digit serial}.jpg`. The serial in the filename is the ground truth used for real-note evaluation. | Derived from `raw/images/` | No |
| `splits/real_split.json` | Frozen 42 train / 13 test split of `cropped_raw/` (seed 2026), used so the same physical notes never appear in both training and evaluation. | Generated once and frozen | Yes |
| `external/hf_nepali_currency/` | 8,000 images from the HuggingFace dataset `34data/nepali-currency-dataset`, plus `manifest.json` and the original `data.parquet`. | [HuggingFace](https://huggingface.co/datasets/34data/nepali-currency-dataset) | No |
| `external/nrb_official/` | 35 official Nepal Rastra Bank specimen scans (front/back pairs and security-feature plates, including the 2020, 2026-04, 2026-07 and 2026-09 series). Specimens carry a diagonal `SPECIMEN` watermark and printed serial `000000`, so they are used for side classification only, never as serial ground truth. | [Nepal Rastra Bank](https://www.nrb.org.np/) banknote pages | No |
| `external/web/` | 175 foreign banknotes (hard negatives) and 7 Nepal currency/coin images from Wikimedia Commons, with `manifest.json` recording title, license, artist and source URL for each file. | Wikimedia Commons | No |
| `external/imagenette/` | Imagenette2-320 (`train/` and `val/`), used as `not_note` negatives. 180 training images per class and 40 validation images per class are sampled by the training script. | [fast.ai Imagenette](https://github.com/fastai/imagenette) (Apache-2.0) | No |
| `generated/hf_rect/` | 8,000 rectified crops (longest side 640 px) produced by `scripts/prepare_hf_dataset.py`. | Generated | No |
| `generated/hf_prep.jsonl` | SIFT pseudo-label records for the HF images: 8,000 rows, 6,948 unique MD5 hashes; 3,271 `nepali_front`, 2,080 `nepali_back`, 2,649 ambiguous (excluded). | Generated | No |
| `generated/digit_strips_synth/` | Synthetic YOLO serial-strip dataset (2,800 train / 300 val 1280x224 strips, 10 Devanagari digit classes) with `data.yaml`. Strips use real note textures, 13 Devanagari fonts, realistic serial sizes (30-95 px tall in-strip), horizontal condensation, letterpress stroke thinning, low-resolution capture simulation, blur, noise and JPEG compression. | Generated | No |
| `generated/digit_glyphs_synth.npz` | 7,824 cropped 64x64 digit glyphs extracted from the synthetic training strips. | Generated | No |
| `generated/digit_strips_real/` | 27 verified real serial strips mined from the 42 training/validation notes (YOLO labels re-derived from the filename serial ground truth), plus `manifest.jsonl`. | Generated | No |
| `generated/digit_strips_real_holdout/` | 9 strips mined from the 13 held-out test notes, used for evaluation only and never for training. | Generated | No |
| `generated/digit_strips_combined/` | Merged detector fine-tuning dataset (synthetic strips + real strips repeated 6×; 2,740 train / 317 val images). | Generated | No |
| `generated/digit_glyphs_real.npz`, `digit_glyphs_real_val.npz` | 432 train and 84 validation 64x64 glyph crops mined from the real training strips. | Generated | No |
| `generated/note_cls_cache/` | Resized image cache for note-classifier training. | Generated | No |

The Devanagari fonts used for synthetic strip rendering live in `models/fonts/`
(Noto, Mukta, Hind, Martel Sans, Palanquin, Khula, Baloo 2, Kalam, Rozha One,
Yatra One, Nirmala UI) and are distributed under their respective open font
licenses (SIL Open Font License / Apache 2.0 / Microsoft font license).

## Data preparation pipeline

Download `data.parquet` from the HuggingFace dataset page into
`data/external/hf_nepali_currency/` (and clone/download Imagenette2-320 into
`data/external/imagenette/`), then run these from the repository root in order:

```powershell
# 1. Extract the 8,000 parquet rows -> images/ + manifest.json
#    (optional: --overwrite rewrites existing image files)
python scripts/extract_hf_dataset.py

# 2. Rectify HF notes and pseudo-label front/back with SIFT matching
#    -> data/generated/hf_rect/, data/generated/hf_prep.jsonl
python scripts/prepare_hf_dataset.py            # optional positional limit

# 3. Synthetic serial strips for the YOLO digit detector + glyph CNN
#    -> data/generated/digit_strips_synth/, data/generated/digit_glyphs_synth.npz
python scripts/build_synthetic_digit_data.py --num-train 2800 --num-val 300 --workers 8

# 4. Extract per-glyph crops from a strip dataset
python scripts/extract_digit_glyphs.py

# 5. Mine verified real strips/glyphs with a trained detector (after step 3-4
#    and YOLO training; see README "Training")
python scripts/build_real_digit_data.py --detector models/checkpoints/digit_detector.pt
```

`scripts/prepare_hf_dataset.py` uses `ProcessPoolExecutor(max_workers=8)` and
SIFT matching against 55 real crops plus official NRB reference images; on a
typical laptop it takes several minutes.  `scripts/download_external_web.py`
documents how the Wikimedia Commons images were collected and writes their
attribution manifest.

## Splits and leakage policy

* `data/splits/real_split.json` is the canonical real-note split.  The 13 test
  notes are held out from the note classifier and the digit detector / glyph
  CNN training, and should not be used for threshold tuning.
* HuggingFace pseudo-labels are split by MD5 hash (`note-split-v1:<md5>`) so
  duplicate uploads cannot cross the train/validation boundary.
* Official NRB specimen images are evaluated separately (`nrb_specimen`) and
  never contribute serial-number ground truth.
* `scripts/build_real_digit_data.py` writes mined real strips from the 13
  held-out notes into a separate `digit_strips_real_holdout/` directory that is
  never used for training or checkpoint selection.

## Licenses and attribution

* Code in this repository: Apache-2.0 (see `LICENSE`).
* HuggingFace `34data/nepali-currency-dataset`: see the dataset card for its
  license and terms.
* Wikimedia Commons images: per-file licenses and author attribution are in
  `data/external/web/manifest.json`; keep the manifest with any redistribution.
* Imagenette: Apache-2.0.
* Nepal Rastra Bank specimen images are public informational material; verify
  the current NRB terms before redistributing them.
