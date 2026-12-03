"""Baseline Convolutional Neural Network built from scratch for CIFAR-10."""

import torch
import torch.nn as nn

try:
    from config import NUM_CLASSES
except ImportError:
    NUM_CLASSES = 10


class BaselineCNN(nn.Module):
    """Custom 3-stage VGG-style CNN for 32x32 RGB image classification.

    Architecture flow for input [B, 3, 32, 32]:
        - Block 1: Conv(3->32)x2 + BN + ReLU + MaxPool(2) + Dropout2d(0.10)  -> [B, 32, 16, 16]
        - Block 2: Conv(32->64)x2 + BN + ReLU + MaxPool(2) + Dropout2d(0.15) -> [B, 64, 8, 8]
        - Block 3: Conv(64->128)x2 + BN + ReLU + MaxPool(2) + Dropout2d(0.20)-> [B, 128, 4, 4]
        - Head: Flatten(2048) -> Linear(2048->256) + BN + ReLU + Dropout(p) -> Linear(256->10)
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout_rate: float = 0.3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate

        self.features = nn.Sequential(
            # Stage 1: [B, 3, 32, 32] -> [B, 32, 16, 16]
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.10),

            # Stage 2: [B, 32, 16, 16] -> [B, 64, 8, 8]
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.15),

            # Stage 3: [B, 64, 8, 8] -> [B, 128, 4, 4]
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.20),
        )

        # Classification head: 128 * 4 * 4 = 2048 flattened features -> num_classes logits
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Apply Kaiming initialization for ReLU conv/linear layers and unit weights for BatchNorm."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning unnormalized class logits of shape [batch_size, num_classes]."""
        x = self.features(x)
        logits = self.classifier(x)
        return logits


if __name__ == "__main__":
    model = BaselineCNN()
    sample = torch.randn(4, 3, 32, 32)
    out = model(sample)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print(f"Total parameters: {total:,} | Trainable: {trainable:,}")
    print(f"Input shape: {tuple(sample.shape)} -> Output shape: {tuple(out.shape)}")
