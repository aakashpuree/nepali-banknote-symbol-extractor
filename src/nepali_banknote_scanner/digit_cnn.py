"""Small convolutional network used to classify 64x64 Devanagari digit crops."""

from __future__ import annotations

import torch
import torch.nn as nn


class GlyphCNN(nn.Module):
    """Four-block CNN for 64x64 glyph crops (10 output classes)."""

    def __init__(self, num_classes: int = 10, in_ch: int = 3):
        super().__init__()

        def block(cin: int, cout: int, pool: bool = True) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            block(in_ch, 32, pool=True),   # 32x32
            block(32, 64, pool=True),      # 16x16
            block(64, 128, pool=True),     # 8x8
            block(128, 192, pool=True),    # 4x4
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(192, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
