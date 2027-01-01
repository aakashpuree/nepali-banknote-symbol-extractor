"""Train the 10-class Devanagari digit classifier on 64x64 glyph crops.

The synthetic glyphs are produced by ``scripts/build_synthetic_digit_data.py``
(``digit_glyphs_synth.npz``).  Verified real glyph crops extracted from
``data/cropped_raw`` can be merged via ``--real-npz`` (see
``scripts/build_real_digit_data.py``).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from nepali_banknote_scanner.digit_cnn import GlyphCNN

ROOT = Path(__file__).resolve().parents[1]
DEV_DIGITS = [chr(0x0966 + i) for i in range(10)]
ASCII_DIGITS = "0123456789"


class GlyphDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        # stored BGR uint8 64x64x3 -> RGB PIL
        img = Image.fromarray(cv2.cvtColor(self.images[idx], cv2.COLOR_BGR2RGB))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def build_transforms(img_size: int):
    train_tf = T.Compose(
        [
            T.RandomAffine(degrees=9, translate=(0.09, 0.09), scale=(0.82, 1.14), shear=4, interpolation=T.InterpolationMode.BILINEAR, fill=0),
            T.ColorJitter(0.35, 0.35, 0.35, 0.06),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.2, 1.4))], p=0.3),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            T.RandomErasing(p=0.08, scale=(0.02, 0.08)),
        ]
    )
    eval_tf = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return train_tf, eval_tf


def stratified_split(labels: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in range(10):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac)))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.array(train_idx), np.array(val_idx)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, list[float], np.ndarray]:
    model.eval()
    correct = 0
    total = 0
    per_class_correct = np.zeros(10)
    per_class_total = np.zeros(10)
    conf = np.zeros((10, 10), dtype=np.int64)
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy()
        ys = y.numpy()
        correct += int((pred == ys).sum())
        total += len(ys)
        for t, p in zip(ys, pred):
            conf[t, p] += 1
        for c in range(10):
            m = ys == c
            per_class_correct[c] += int((pred[m] == c).sum())
            per_class_total[c] += int(m.sum())
    per_class = (per_class_correct / np.maximum(per_class_total, 1)).tolist()
    return correct / max(total, 1), per_class, conf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synth-npz", type=Path, default=ROOT / "data/generated/digit_glyphs_synth.npz")
    parser.add_argument("--real-npz", type=Path, default=None, help="Optional verified real glyph crops npz")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--real-weight", type=int, default=1, help="Repeat real glyph samples this many times")
    parser.add_argument("--init", type=Path, default=None, help="Optional checkpoint to fine-tune from")
    parser.add_argument("--out", type=Path, default=ROOT / "models/checkpoints/digit_classifier.pt")
    parser.add_argument("--history", type=Path, default=ROOT / "artifacts/train_digit_classifier_history.json")
    args = parser.parse_args()

    torch.manual_seed(7)
    np.random.seed(7)
    random.seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    z = np.load(args.synth_npz)
    images = z["images"]
    labels = z["labels"].astype(np.int64)
    print("synth glyphs:", images.shape, "counts:", np.bincount(labels, minlength=10).tolist(), flush=True)

    if args.real_npz is not None and args.real_npz.is_file():
        zr = np.load(args.real_npz)
        r_images = zr["images"]
        r_labels = zr["labels"].astype(np.int64)
        print("real glyphs:", r_images.shape, "counts:", np.bincount(r_labels, minlength=10).tolist(), flush=True)
    else:
        r_images = np.zeros((0, args.img_size, args.img_size, 3), dtype=np.uint8)
        r_labels = np.zeros((0,), dtype=np.int64)
    if len(r_images) and args.real_weight > 1:
        r_images = np.concatenate([r_images] * args.real_weight, axis=0)
        r_labels = np.concatenate([r_labels] * args.real_weight, axis=0)
        print(f"real glyphs repeated x{args.real_weight}: {r_images.shape}", flush=True)

    train_idx, val_idx = stratified_split(labels, 0.08, 7)
    train_tf, eval_tf = build_transforms(args.img_size)

    train_images = np.concatenate([images[train_idx], r_images], axis=0) if len(r_images) else images[train_idx]
    train_labels = np.concatenate([labels[train_idx], r_labels], axis=0) if len(r_labels) else labels[train_idx]
    val_images = images[val_idx]
    val_labels = labels[val_idx]

    train_loader = DataLoader(GlyphDataset(train_images, train_labels, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(GlyphDataset(val_images, val_labels, eval_tf), batch_size=256, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = GlyphCNN().to(device)
    if args.init is not None:
        ckpt = torch.load(str(args.init), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"initialised glyph CNN from {args.init} (val_acc={ckpt.get('val_acc')})", flush=True)
    print("params:", sum(p.numel() for p in model.parameters()), flush=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.02)

    best_acc = -1.0
    best_conf = None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss) * x.size(0)
            seen += x.size(0)
        scheduler.step()
        acc, per_class, conf = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "loss": round(loss_sum / max(seen, 1), 4), "val_acc": round(acc, 4)})
        print(f"epoch {epoch:02d} loss={loss_sum / max(seen, 1):.4f} val_acc={acc:.4f} per_class={[round(v, 2) for v in per_class]} elapsed={time.time() - t0:.0f}s", flush=True)
        if acc > best_acc:
            best_acc = acc
            best_conf = conf
            torch.save(
                {
                    "arch": "glyph_cnn_v1",
                    "classes": DEV_DIGITS,
                    "ascii": ASCII_DIGITS,
                    "img_size": args.img_size,
                    "state_dict": model.state_dict(),
                    "val_acc": acc,
                    "per_class_acc": per_class,
                },
                args.out,
            )
            print(f"  saved best -> {args.out} ({acc:.4f})", flush=True)

    print("confusion (rows true, cols pred):", flush=True)
    print(best_conf, flush=True)
    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.history.write_text(json.dumps({"best_acc": best_acc, "history": history, "confusion": best_conf.tolist() if best_conf is not None else None}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
