"""Residual CNN architecture built from scratch using custom ResidualBlock modules."""

import sys
from pathlib import Path
import torch
import torch.nn as nn

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import NUM_CLASSES
from models.residual_block import ResidualBlock


class ResidualCNN(nn.Module):
    """Custom CIFAR-10 Residual Network without any pretrained weights or torchvision ResNet.

    Architecture flow for input [B, 3, 32, 32]:
        - Stem: Conv(3->32, 3x3, stride=1) + BN + ReLU           -> [B, 32, 32, 32]
        - Stage 1: ResidualBlock(32->32, stride=1)               -> [B, 32, 32, 32]
        - Stage 2: ResidualBlock(32->64, stride=2) + (64->64)    -> [B, 64, 16, 16]
        - Stage 3: ResidualBlock(64->128, stride=2) + (128->128) -> [B, 128, 8, 8]
        - Head: AdaptiveAvgPool2d(1) -> Flatten(128) -> Dropout -> Linear(128->10)
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout_rate: float = 0.3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        # Stem preserves full 32x32 resolution (unlike ImageNet's 7x7 stride-2 + maxpool stem)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Residual feature extraction stages (combining identity & 1x1 projection shortcuts)
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 32, stride=1, dropout_rate=0.05),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(32, 64, stride=2, dropout_rate=0.10),
            ResidualBlock(64, 64, stride=1, dropout_rate=0.10),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(64, 128, stride=2, dropout_rate=0.15),
            ResidualBlock(128, 128, stride=1, dropout_rate=0.15),
        )

        # Global Average Pooling reduces [B, 128, 8, 8] -> [B, 128] with zero dense FC bloat
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Apply Kaiming initialization for ReLU conv/linear layers and unit scale for BatchNorm."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits of shape [batch_size, num_classes]."""
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.global_pool(x)
        logits = self.classifier(x)
        return logits


if __name__ == "__main__":
    model = ResidualCNN()
    sample = torch.randn(4, 3, 32, 32)
    out = model(sample)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print(f"Total parameters: {total:,} | Trainable: {trainable:,}")
    print(f"Input shape: {tuple(sample.shape)} -> Output shape: {tuple(out.shape)}")
