# Initial dataset audit

Audit performed on the supplied source images before any image-content
transformation.

| Check | Finding |
| --- | --- |
| Image count | 55 JPEG files in `data/raw/images` |
| Camera-size images | 22 at 3120×4160 (12.98 MP) |
| Gallery-size images | 33 at 720×1600 (1.15 MP) |
| Exact duplicates | None, based on SHA-256 hashes |
| Side labels | Front only (`cropped_raw` / `raw`) |
| Serial ground truth | Encoded in `data/cropped_raw` filenames: `{denomination}_{6-digit serial}.jpg` |
| Visible notes sampled | NPR 5, 10, 20, 50, 100, 500 and 1000 fronts across series |

The two resolution groups and sequential capture names suggest that many images
may be related captures.  The frozen split in `data/splits/real_split.json`
(42 train / 13 test, seed 2026) keeps physical notes separated between training
and evaluation; the 13 test notes are never used for training or checkpoint
selection.  `scripts/inspect_dataset.py` generates a fresh full manifest and
validates that each image can be opened after the local environment is
installed.
