"""Torchvision-based Nepali banknote side / verification classifier.

The classifier assigns a rectified note crop to one of four classes:

* ``nepali_front``   - front side of a Nepali banknote
* ``nepali_back``    - back side of a Nepali banknote
* ``other_banknote`` - a banknote from another country
* ``not_note``       - any image that is not a banknote

It is trained to be rotation invariant, so front/back verification still works
when the note is sideways or upside down; the serial reader resolves the
orientation separately while reading the serial number.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode

from .models import NOTE_CLASSIFIER_FILE, NOTE_CLASSES, require_model_file, resolve_device

DEFAULT_MEAN = (0.485, 0.456, 0.406)
DEFAULT_STD = (0.229, 0.224, 0.225)


def _build_backbone(arch: str, num_classes: int) -> nn.Module:
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported classifier architecture: {arch}")


class NoteClassifier:
    """Loads a trained checkpoint once and classifies note crops."""

    def __init__(self, checkpoint: Path | None = None, device: str | None = None):
        path = checkpoint or require_model_file(NOTE_CLASSIFIER_FILE)
        self.device_name = resolve_device(device)
        self.torch_device = torch.device(self.device_name if self.device_name in ("cpu", "cuda") else ("cuda" if self.device_name.isdigit() else self.device_name))
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        self.arch = ckpt.get("arch", "efficientnet_b0")
        self.classes: list[str] = list(ckpt.get("classes", NOTE_CLASSES))
        self.img_size = int(ckpt.get("img_size", 224))
        self.mean = tuple(ckpt.get("mean", DEFAULT_MEAN))
        self.std = tuple(ckpt.get("std", DEFAULT_STD))
        self.model = _build_backbone(self.arch, len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.torch_device).eval()
        # Two complementary views are averaged at inference: the full note
        # squashed to a square (matches RandomResizedCrop scale near 1.0) and a
        # center crop at native aspect (matches tighter crops).  Each view is
        # also evaluated rotated 180 degrees as cheap test-time augmentation.
        # This fixed clean specimen scans that a single center crop misread.
        to_tensor = [transforms.ToTensor(), transforms.Normalize(self.mean, self.std)]
        self.full_transform = transforms.Compose(
            [transforms.Resize((self.img_size, self.img_size), interpolation=InterpolationMode.BICUBIC)] + to_tensor
        )
        self.crop_transform = transforms.Compose(
            [
                transforms.Resize(int(round(self.img_size * 1.14)), interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(self.img_size),
            ]
            + to_tensor
        )
        self.transform = self.full_transform

    @torch.no_grad()
    def predict(self, image_bgr: np.ndarray) -> dict:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image passed to NoteClassifier.")
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        views = [
            self.full_transform(pil),
            self.full_transform(pil.rotate(180)),
            self.crop_transform(pil),
            self.crop_transform(pil.rotate(180)),
        ]
        tensor = torch.stack(views).to(self.torch_device)
        logits = self.model(tensor)
        probs = torch.softmax(logits.float(), dim=1).mean(dim=0).cpu().numpy()
        order = np.argsort(probs)[::-1]
        top_idx = int(order[0])
        return {
            "label": self.classes[top_idx],
            "confidence": round(float(probs[top_idx]), 4),
            "probabilities": {self.classes[i]: round(float(probs[i]), 4) for i in range(len(self.classes))},
        }
