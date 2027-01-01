# Dataset splits

`real_split.json` is the frozen train/test split of `data/cropped_raw/`
(42 train / 13 test, seed 2026).  The 13 held-out test notes are:

```
1000_070802.jpg  100_380620.jpg  100_560615.jpg  10_062106.jpg
10_661127.jpg    10_670510.jpg   20_065815.jpg   20_068317.jpg
500_670705.jpg   50_660428.jpg   5_150701.jpg    5_350705.jpg
5_770216.jpg
```

Keep this split fixed when comparing models or retraining so results remain
comparable.  The test notes are excluded from note-classifier training and real
strip/glyph mining, should not be used for threshold tuning, and are only
scanned by `scripts/evaluate_pipeline.py`.
