# Model assets

This directory holds everything the scanner loads locally.  Weights and caches
are not tracked in git; only this README and `checkpoints/.gitkeep` are.

```
models/
  checkpoints/
    note_classifier.pt     EfficientNet-B0 note classifier (16 MB)
    digit_detector.pt      YOLO11s Devanagari digit detector (~19 MB)
    digit_classifier.pt    GlyphCNN digit verifier (3.5 MB)
  fonts/                   Devanagari fonts for synthetic strip rendering
  clip/                    optional CLIP weights (experimentation only)
  torch_cache/             torchvision pretrained weights cache (training only)
  runs/                    Ultralytics training runs and plots
```

## Getting the checkpoints

1. **Train** the three checkpoints locally following the "Training" section of
   the root `README.md` (training needs the datasets described in
   `data/README.md`), or copy your trained checkpoints into
   `models/checkpoints/` (`note_classifier.pt`, `digit_detector.pt`,
   `digit_classifier.pt`).

Set `NBS_MODELS_DIR` to load checkpoints from a different directory.

## Pretrained weights needed for training

- `yolo11s.pt` in the repository root (Ultralytics YOLO11s, downloaded
  automatically by Ultralytics if you have internet access).
- torchvision ImageNet weights for EfficientNet-B0, cached under
  `models/torch_cache/` by `scripts/train_note_classifier.py`.

Inference never downloads anything: it only reads the three local checkpoint
files.
