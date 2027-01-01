"""Train the Nepali banknote side / verification classifier.

Classes:
    0 nepali_front   - front (obverse) side of a Nepali banknote
    1 nepali_back    - back (reverse) side of a Nepali banknote
    2 other_banknote - a banknote from another country (hard negative)
    3 not_note       - a photo that is not a banknote (Imagenette / coins)

Training data:
    * HuggingFace Nepali currency images rectified in ``data/generated/hf_rect``
      and pseudo-labelled front/back with SIFT inlier matching
      (``data/generated/hf_prep.jsonl``).
    * Clean front crops in ``data/cropped_raw`` (train split only).
    * Wikimedia Commons foreign banknotes in ``data/external/web/foreign``.
    * Imagenette2-320 training photos as ``not_note``.

Held-out clean evaluation:
    * ``data/cropped_raw`` test split fronts
    * official NRB specimen obverse/reverse images
    * held-out foreign banknotes
    * Imagenette validation photos
    * HuggingFace validation split (noisy SIFT labels)

The model is trained to be rotation invariant (random 90 degree quarter turns),
because side verification should work even when the note is held sideways or
upside down.  Orientation for serial reading is handled by the strip reader.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch_cache"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler  # noqa: E402
from torchvision import models, transforms  # noqa: E402
from torchvision.transforms import InterpolationMode  # noqa: E402
from torchvision.transforms import functional as TF  # noqa: E402

CLASSES = ["nepali_front", "nepali_back", "other_banknote", "not_note"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

NRB_SPECIMEN_FILES = [
    ("2020_11_1000_note_front_img-1.png", 0),
    ("2020_11_1000_note_back_img-1.png", 1),
    ("2026_07_500_note_front_img.png", 0),
    ("2026_07_500_note_back_img.png", 1),
    ("2026_04_100_front_462026.png", 0),
    ("2026_04_100_back_462026.png", 1),
    ("2026_09_OBVERSE.png", 0),
    ("2026_09_REVERSE.png", 1),
]


def hf_split_key(md5: str) -> float:
    h = hashlib.md5(("note-split-v1:" + md5).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def hf_label(rec: dict, min_inliers: int = 18, margin: int = 10) -> int | None:
    f = rec["best_front"]["inliers"]
    b = rec["best_back"]["inliers"]
    if f >= min_inliers and f > b + margin:
        return 0
    if b >= min_inliers and b > f + margin:
        return 1
    return None


class RandomQuarterTurn:
    def __init__(self, p: float = 0.75):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            k = random.randint(0, 3)
            if k:
                return TF.rotate(img, 90 * k)
        return img


def build_transforms(img_size: int = 224):
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.68, 1.0), ratio=(0.78, 1.28), interpolation=InterpolationMode.BICUBIC),
            RandomQuarterTurn(p=0.7),
            transforms.RandomRotation(7, interpolation=InterpolationMode.BILINEAR),
            transforms.ColorJitter(0.32, 0.32, 0.32, 0.06),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.2, 2.0))], p=0.25),
            transforms.RandomAdjustSharpness(2.0, p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.08, scale=(0.02, 0.06)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    return train_tf, eval_tf


WATERMARK_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _load_watermark_font(size: int) -> ImageFont.ImageFont:
    for candidate in WATERMARK_FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def add_specimen_watermark(img: Image.Image, text: str = "SPECIMEN", angle: float = -24.0, alpha: float = 0.62) -> Image.Image:
    """Overlay a semi-transparent diagonal red watermark like official NRB specimens."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    font = _load_watermark_font(max(14, int(h * 0.17)))
    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    bbox = probe.textbbox((0, 0), text, font=font)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    txt = Image.new("RGBA", (tw + max(8, th // 4), th + max(8, th // 2)), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(txt)
    d2.text((max(4, th // 8) - bbox[0], max(4, th // 4) - bbox[1]), text, font=font, fill=(220, 24, 24, int(255 * alpha)))
    txt = txt.rotate(angle, expand=True, resample=Image.BICUBIC)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    layer.alpha_composite(txt, (max(0, (w - txt.width) // 2), max(0, (h - txt.height) // 2)))
    return Image.alpha_composite(rgb.convert("RGBA"), layer).convert("RGB")


class ImageListDataset(Dataset):
    def __init__(self, samples: list[tuple[str, int]], transform, specimen_p: float = 0.0):
        self.samples = samples
        self.transform = transform
        self.specimen_p = float(specimen_p)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((64, 64, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(img)
        if self.specimen_p > 0 and label in (0, 1) and random.random() < self.specimen_p:
            word = random.choice(["SPECIMEN", "SPECIMEN", "SAMPLE", "NRB"])
            pil = add_specimen_watermark(pil, text=word, angle=random.choice([-28.0, -24.0, -18.0, 24.0]), alpha=random.uniform(0.45, 0.68))
        return self.transform(pil), label


def collect_data() -> dict[str, list[tuple[str, int]]]:
    data: dict[str, list[tuple[str, int]]] = {
        "hf_train": [],
        "hf_val": [],
        "front_train": [],
        "front_eval": [],
        "nrb_eval": [],
        "foreign_train": [],
        "foreign_eval": [],
        "note_train": [],
        "note_eval": [],
        "nrb_train": [],
        "nrb_eval": [],
    }

    # --- HuggingFace dataset pseudo-labels (dedupe by md5) -----------------
    prep = [json.loads(line) for line in (ROOT / "data/generated/hf_prep.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    for rec in prep:
        if "error" in rec:
            continue
        label = hf_label(rec)
        if label is None or rec["md5"] in seen:
            continue
        seen.add(rec["md5"])
        path = ROOT / "data/generated/hf_rect" / (Path(rec["filename"]).stem + ".jpg")
        if not path.is_file():
            continue
        bucket = "hf_val" if hf_split_key(rec["md5"]) < 0.12 else "hf_train"
        data[bucket].append((str(path), label))

    # --- Real camera crops (front only), honoring the split ---------------
    split = json.loads((ROOT / "data/splits/real_split.json").read_text(encoding="utf-8"))
    test_names = set(split["test"])
    for path in sorted((ROOT / "data/cropped_raw").glob("*.jpg")):
        item = (str(path), 0)
        if path.name in test_names:
            data["front_eval"].append(item)
        else:
            data["front_train"].append(item)

    # --- Official NRB specimens: clean scans / new 2026 series -------------
    # These cover denominations and the 2026 series that are missing from the
    # HuggingFace subset.  They are added to training (repeated with different
    # augmentation) and also evaluated separately as an in-domain sanity check.
    for fname, label in NRB_SPECIMEN_FILES:
        path = ROOT / "data/external/nrb_official" / fname
        if path.is_file():
            data["nrb_train"].append((str(path), label))
            data["nrb_eval"].append((str(path), label))

    # --- Foreign banknotes (hard negatives) -------------------------------
    web_manifest = json.loads((ROOT / "data/external/web/manifest.json").read_text(encoding="utf-8"))
    foreign_paths = [str(ROOT / "data/external/web" / e["file"]) for e in web_manifest.get("foreign", [])]
    for i, path in enumerate(sorted(foreign_paths)):
        bucket = "foreign_eval" if i % 5 == 4 else "foreign_train"
        data[bucket].append((path, 2))

    # --- Non-note photos (Imagenette) -------------------------------------
    img_root = ROOT / "data/external/imagenette/imagenette2-320"
    rng = random.Random(17)
    for cls_dir in sorted((img_root / "train").iterdir()):
        files = sorted(cls_dir.glob("*.JPEG"))
        rng.shuffle(files)
        for p in files[:180]:
            data["note_train"].append((str(p), 3))
    val_files: list[Path] = []
    for cls_dir in sorted((img_root / "val").iterdir()):
        files = sorted(cls_dir.glob("*.JPEG"))
        rng.shuffle(files)
        val_files.extend(files[:40])
    for p in val_files:
        data["note_eval"].append((str(p), 3))

    # --- Nepali coins from Wikipedia (not a banknote) ---------------------
    coin_dir = ROOT / "data/external/web/nepal_wikipedia"
    if coin_dir.is_dir():
        for p in sorted(coin_dir.glob("*")):
            name = p.name.lower()
            if "coin" in name or "paisa" in name:
                data["note_train"].append((str(p), 3))

    return data


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        ps.append(logits.float().softmax(dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def precache(samples: list[tuple[str, int]], cache_dir: Path, max_side: int = 320) -> list[tuple[str, int]]:
    """Resize training images once to speed up repeated epochs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[tuple[str, int]] = []
    new_files = 0
    for path, label in samples:
        key_hex = hashlib.sha1(path.encode("utf-8")).hexdigest()[:20]
        cached = cache_dir / f"{key_hex}.jpg"
        if not cached.is_file():
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]
            scale = min(1.0, max_side / max(h, w))
            if scale < 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(cached), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            new_files += 1
        out.append((str(cached), label))
    if new_files:
        print(f"precache: wrote {new_files} resized images to {cache_dir}", flush=True)
    return out


def merge_groups(data: dict[str, list[tuple[str, int]]], keys: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for k in keys:
        out.extend(data[k])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3_large", "convnext_tiny"])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--nrb-repeats", type=int, default=10, help="Repeat official NRB specimen images in training")
    parser.add_argument("--specimen-aug", type=float, default=0.0, help="Probability of overlaying a diagonal SPECIMEN watermark during training")
    parser.add_argument("--init", type=Path, default=None, help="Optional checkpoint to initialise/fine-tune from")
    parser.add_argument("--history", type=Path, default=ROOT / "artifacts" / "train_note_classifier_history.json")
    parser.add_argument("--out", type=Path, default=ROOT / "models/checkpoints/note_classifier.pt")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}", flush=True)

    data = collect_data()
    for k, v in data.items():
        print(f"  {k:14s} {len(v):5d}", flush=True)

    train_keys = ["hf_train", "front_train", "foreign_train", "note_train", "nrb_train"]
    raw_train_samples = merge_groups(data, train_keys)
    # Repeat the official specimen scans (which include the 2026 series) so
    # they contribute meaningfully despite their small count.
    if args.nrb_repeats > 1:
        raw_train_samples = raw_train_samples + data["nrb_train"] * (args.nrb_repeats - 1)
    train_samples = precache(raw_train_samples, ROOT / "data/generated/note_cls_cache")
    train_tf, eval_tf = build_transforms(args.img_size)

    train_ds = ImageListDataset(train_samples, train_tf, specimen_p=args.specimen_aug)
    labels_arr = np.array([y for _, y in train_samples])
    counts = np.bincount(labels_arr, minlength=len(CLASSES)).astype(np.float64)
    print("train class counts:", dict(zip(CLASSES, counts.astype(int))), flush=True)
    # moderate class balancing: weight ~ 1 / count^0.45
    per_class_w = 1.0 / np.power(np.maximum(counts, 1.0), 0.45)
    per_class_w = per_class_w / per_class_w.mean()
    sample_w = per_class_w[labels_arr]
    sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double), num_samples=len(train_samples), replacement=True)
    print("class sampling weights:", {c: round(float(w), 3) for c, w in zip(CLASSES, per_class_w)}, flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)

    eval_sets = {
        "hf_val": merge_groups(data, ["hf_val"]),
        "clean_mix": merge_groups(data, ["front_eval", "foreign_eval", "note_eval"]),
        "front_eval": merge_groups(data, ["front_eval"]),
        "foreign_eval": merge_groups(data, ["foreign_eval"]),
        "note_eval": merge_groups(data, ["note_eval"]),
        "nrb_specimen": merge_groups(data, ["nrb_eval"]),
    }
    eval_loaders = {k: DataLoader(ImageListDataset(v, eval_tf), batch_size=128, shuffle=False, num_workers=args.workers, pin_memory=True) for k, v in eval_sets.items()}

    # --- Model ------------------------------------------------------------
    if args.arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(CLASSES))
    elif args.arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(CLASSES))
    else:
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, len(CLASSES))
    if args.init is not None:
        init_ckpt = torch.load(str(args.init), map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["state_dict"])
        print(f"initialised weights from {args.init} (previous epoch {init_ckpt.get('epoch')})", flush=True)
    model = model.to(device)
    print("params(M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 2), flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader), eta_min=args.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    best_epoch = -1
    history: list[dict] = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach()) * x.size(0)
            seen += x.size(0)
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss={running_loss / seen:.4f} elapsed={time.time() - t0:.0f}s", flush=True)

        # --- evaluation ---------------------------------------------------
        metrics: dict[str, dict] = {}
        for name, loader in eval_loaders.items():
            ys, probs = predict_logits(model, loader, device)
            preds = probs.argmax(axis=1)
            acc = float((preds == ys).mean()) if len(ys) else 0.0
            per_class = {}
            recalls = []
            for ci, cname in enumerate(CLASSES):
                mask = ys == ci
                if mask.sum() > 0:
                    rec = float((preds[mask] == ci).mean())
                    per_class[cname] = round(rec, 3)
                    recalls.append(rec)
            metrics[name] = {"n": int(len(ys)), "acc": round(acc, 4), "macro_recall": round(float(np.mean(recalls)), 4) if recalls else 0.0, "recall": per_class}
        clean = metrics["clean_mix"]
        score = clean["macro_recall"] * 0.75 + metrics["hf_val"]["macro_recall"] * 0.25
        history.append({"epoch": epoch, "train_loss": round(running_loss / max(seen, 1), 4), "score": round(score, 4), "metrics": metrics})
        print(
            f"EPOCH {epoch:02d} loss={running_loss / max(seen, 1):.4f} hf_val={metrics['hf_val']['macro_recall']:.3f} "
            f"clean_macro={clean['macro_recall']:.3f} clean_acc={clean['acc']:.3f} score={score:.4f} elapsed={time.time() - t0:.0f}s",
            flush=True,
        )
        for name in ("clean_mix", "hf_val", "nrb_specimen"):
            print(f"    {name}: acc={metrics[name]['acc']:.3f} recall={metrics[name]['recall']}", flush=True)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(
                {
                    "arch": args.arch,
                    "classes": CLASSES,
                    "img_size": args.img_size,
                    "mean": MEAN,
                    "std": STD,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "score": score,
                    "metrics": metrics,
                },
                args.out,
            )
            print(f"  saved best -> {args.out} (score={score:.4f})", flush=True)

    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.history.write_text(json.dumps({"best_epoch": best_epoch, "best_score": best_score, "history": history}, indent=1), encoding="utf-8")
    print(f"done best_epoch={best_epoch} best_score={best_score:.4f} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
