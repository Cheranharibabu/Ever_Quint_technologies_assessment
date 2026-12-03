# Baseline CNN vs Residual CNN - Experimental Comparison Report

## 1. Summary Comparison Table

| Metric | Baseline CNN | Residual CNN | Difference (Residual - Baseline) |
| --- | ---: | ---: | ---: |
| Total Parameters | 814,826 | 678,058 | -136,768 |
| Trainable Parameters | 814,826 | 678,058 | -136,768 |
| Training Duration (s) | 1391.0 | 2664.7 | +1273.6 |
| Final Train Accuracy | 79.68% | 79.82% | +0.14% |
| Best Validation Accuracy | 83.38% | 82.08% | -1.30% |
| Test Accuracy | 83.09% | 81.86% | -1.23% |
| Test Loss | 0.4997 | 0.5204 | +0.0207 |
| Macro F1-Score | 0.8293 | 0.8181 | -0.0112 |
| Misclassified Test Images | 1,691 / 10,000 | 1,814 / 10,000 | +123 |

## 2. Per-Class Test Accuracy & F1-Score

| Class | Baseline Acc | Residual Acc | Acc Delta | Baseline F1 | Residual F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Airplane | 84.20% | 83.60% | -0.60% | 0.8416 | 0.8343 |
| Automobile | 92.60% | 91.70% | -0.90% | 0.9251 | 0.9202 |
| Bird | 72.20% | 70.50% | -1.70% | 0.7608 | 0.7332 |
| Cat | 61.10% | 63.60% | +2.50% | 0.6659 | 0.6601 |
| Deer | 84.00% | 80.70% | -3.30% | 0.8191 | 0.8030 |
| Dog | 78.00% | 76.70% | -1.30% | 0.7489 | 0.7291 |
| Frog | 88.70% | 84.90% | -3.80% | 0.8578 | 0.8352 |
| Horse | 87.40% | 84.00% | -3.40% | 0.8758 | 0.8571 |
| Ship | 90.40% | 91.20% | +0.80% | 0.9058 | 0.9084 |
| Truck | 92.30% | 91.70% | -0.60% | 0.8918 | 0.8999 |

## 3. Architectural Changes & Residual Learning Analysis

### What changed in the Residual CNN?
- Replaced sequential plain convolutional blocks + max-pooling + large `2048 -> 256` dense FC head in `BaselineCNN` with a `32 -> 32 -> 64 -> 128` Residual CNN built from custom `ResidualBlock` modules.
- Replaced aggressive early max-pooling with strided residual stages (`stride=2` with `1x1` projection shortcuts) and replaced the dense FC layer with `AdaptiveAvgPool2d((1, 1))` + `Linear(128, 10)`.

### Why were residual connections introduced and how do skip connections help?
- As networks deepen, plain stacked convolutions suffer from optimization degradation and vanishing/attenuated gradients.
- Each `ResidualBlock` computes `H(x) = ReLU(F(x) + S(x))`, where `F(x)` learns the residual mapping and `S(x)` is either an identity pass-through or a `1x1` Conv+BN projection shortcut when spatial resolution or channel width changes.
- During backpropagation, the additive shortcut creates an unimpeded gradient highway directly to earlier layers, stabilizing optimization and improving feature reuse.

### Experimental Observations
- **Outcome**: Under the fixed 12-epoch budget, the Residual CNN achieved 81.86% test accuracy compared to 83.09% for the Baseline CNN (-1.23 percentage points).
- **Parameter efficiency & feature trade-offs**: Replacing the flattened `2048 -> 256` fully connected layer with Global Average Pooling reduced total parameters by `136,768` (`678,058` vs `814,826`, `-16.8%`). However, under a fixed 12-epoch `AdamW` budget, `BaselineCNN` converged faster on classes with strong local texture cues (`Frog`, `Horse`, `Deer`), whereas `ResidualCNN` improved on `Cat` (`+2.50%`) and `Ship` (`+0.80%`) and matched training accuracy (`79.82%` vs `79.68%`).
- **Remaining limitations**: Training was conducted on CPU over `12` epochs without Mixup/CutMix, label smoothing, or wider residual channels (e.g., 64-128-256-512), and `Dropout2d` inside residual branches slows early convergence when combined with Global Average Pooling.

## 4. Generated Visual Comparisons

- Validation Accuracy Comparison: `D:\Ever Quint\CIFAR-10 Image Classification\outputs\plots\comparison_accuracy.png`
- Validation Loss Comparison: `D:\Ever Quint\CIFAR-10 Image Classification\outputs\plots\comparison_loss.png`
- Per-Class Accuracy Comparison: `D:\Ever Quint\CIFAR-10 Image Classification\outputs\plots\comparison_per_class_accuracy.png`
