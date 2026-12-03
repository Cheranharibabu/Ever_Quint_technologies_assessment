"""Custom Residual Block implementation from scratch in PyTorch.

How the residual (skip) connection works:
1. Main branch F(x) applies two 3x3 convolutions with BatchNorm and ReLU:
       F(x) = BN(Conv3x3(ReLU(BN(Conv3x3(x)))))
2. Shortcut branch S(x) carries the input x directly forward:
   - Identity shortcut: When input and output share the same channel count and spatial
     resolution (in_channels == out_channels and stride == 1), S(x) = x via nn.Identity().
   - Projection shortcut: When spatial downsampling (stride > 1) or channel expansion
     (in_channels != out_channels) occurs, S(x) uses a 1x1 convolution with the same stride
     plus BatchNorm2d to project x into the exact shape [B, out_channels, H_out, W_out].
3. Element-wise addition H(x) = F(x) + S(x) followed by ReLU ensures gradients can flow
   directly back through S(x) without vanishing across deeper layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Two-layer residual block with automatic identity or 1x1 projection shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

        # First 3x3 conv handles optional spatial downsampling via stride
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()

        # Second 3x3 conv preserves spatial dimensions (stride=1)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut path: identity if shapes match, otherwise 1x1 projection + BatchNorm
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
            self.uses_projection = True
        else:
            self.shortcut = nn.Identity()
            self.uses_projection = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute ReLU(F(x) + S(x)) after verifying tensor shapes match."""
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))

        if out.shape != identity.shape:
            raise RuntimeError(
                f"Residual addition shape mismatch: main={tuple(out.shape)} vs shortcut={tuple(identity.shape)}"
            )

        out = F.relu(out + identity, inplace=True)
        return out
