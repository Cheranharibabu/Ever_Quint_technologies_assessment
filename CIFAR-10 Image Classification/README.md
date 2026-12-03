# CIFAR-10 Image Classification (Baseline CNN vs Custom Residual CNN)

End-to-end PyTorch deep learning project built from scratch for multi-class image classification on the CIFAR-10 dataset, including a reproducible data pipeline, a custom VGG-style **Baseline CNN**, an improved **Residual CNN** with custom `ResidualBlock` skip connections, full evaluation and comparison reporting, automated unit tests, a unified CLI, and an optional FastAPI inference service.

---

## 1. Project Overview

This repository implements two convolutional neural network architectures completely from scratch in PyTorch (without any pretrained weights or `torchvision.models`):

1. **`BaselineCNN`** (`814,826` parameters): A 3-stage convolutional network (`32 -> 64 -> 128` channels) with Batch Normalization, ReLU activations, `2x2` Max Pooling, spatial `Dropout2d`, and a dense `2048 -> 256 -> 10` classification head.
2. **`ResidualCNN`** (`678,058` parameters): An improved architecture built from custom `ResidualBlock` modules featuring identity shortcuts, `1x1` Conv+BatchNorm projection shortcuts for downsampling/channel expansion, and Global Average Pooling (`AdaptiveAvgPool2d`) before the `128 -> 10` linear head.

Both models were trained and evaluated under identical conditions (`12` epochs, `batch_size=128`, `AdamW`, `CosineAnnealingLR`, `seed=42`) on CPU (`PyTorch 2.15.0+cpu`).

---

## 2. Assignment Objectives

- Build an automated, reproducible CIFAR-10 data loading, augmentation, and normalization pipeline.
- Implement a custom Baseline CNN from scratch with Conv2d, BatchNorm, ReLU, MaxPool, Dropout, and a 10-class classification head.
- Build a reusable training engine supporting `CrossEntropyLoss`, `AdamW`/`SGD`, LR scheduling, gradient clipping, best/latest checkpointing, and training resumption.
- Implement a custom `ResidualBlock` (identity + projection shortcuts) and `ResidualCNN` from scratch.
- Train and evaluate both models on the 10,000-image CIFAR-10 test set with loss, accuracy, precision, recall, F1-score, per-class accuracy, confusion matrices, and misclassified image inspection.
- Compare both architectures quantitatively and qualitatively with real experimental metrics.
- Provide unit tests (`pytest`), a unified CLI (`main.py`), an optional FastAPI inference API (`app.py`), and interview preparation documentation.

---

## 3. Dataset Explanation

The **CIFAR-10** dataset consists of **60,000** `32x32` RGB color images across **10 mutually exclusive classes** (`6,000` images per class):

- `Airplane`, `Automobile`, `Bird`, `Cat`, `Deer`, `Dog`, `Frog`, `Horse`, `Ship`, `Truck`

Split used in this project (`val_split=0.1`, `seed=42`):
- **Training set**: `45,000` images (balanced ~`4,468–4,529` per class)
- **Validation set**: `5,000` images (`471–532` per class)
- **Test set**: `10,000` images (`1,000` per class)

![CIFAR-10 Sample Grid](outputs/plots/cifar10_sample_grid.png)

---

## 4. Dataset Preprocessing

Implemented in [utils/transforms.py](utils/transforms.py) and [utils/dataset.py](utils/dataset.py):

- **Training transforms**:
  - `RandomCrop(32, padding=4)` for translation invariance without losing edge context.
  - `RandomHorizontalFlip(p=0.5)` for left-right reflection invariance.
  - `ToTensor()` scaling pixel values from `[0, 255]` to `[0.0, 1.0]`.
  - `Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))` to zero-center and standardize RGB channels.
- **Validation, Test & Inference transforms**:
  - Strictly deterministic: `Resize((32, 32))`, `ToTensor()`, `Normalize(...)` with no stochastic augmentation.
  - Separate `CIFAR10` dataset instances are used for training and validation indices so validation images are never randomly cropped or flipped.
- **Windows-safe `DataLoader`**: Configured with `num_workers=0` and `pin_memory=(True and cuda_available)` to run cleanly on both CPU and CUDA systems.

---

## 5. Project Architecture

```text
CIFAR-10 Image Classification/
├── data/                         # Downloaded CIFAR-10 dataset archive & extracted batches
├── models/
│   ├── __init__.py               # Model factory (build_model) & parameter counter
│   ├── baseline_cnn.py           # BaselineCNN from scratch
│   ├── residual_block.py         # Custom ResidualBlock (identity & 1x1 projection shortcuts)
│   └── residual_cnn.py           # ResidualCNN built from ResidualBlock stages
├── training/
│   ├── __init__.py
│   ├── checkpoint.py             # Best/latest checkpoint save & load utilities
│   ├── trainer.py                # Reusable Trainer engine (fit, validate, resume, LR scheduler)
│   ├── train.py                  # Training orchestration + curve plotting
│   └── evaluate.py               # Test evaluation, comparison report, and single-image prediction
├── utils/
│   ├── __init__.py
│   ├── dataset.py                # CIFAR-10 download, reproducible split, DataLoaders, validation
│   ├── transforms.py             # Train/eval/inference transforms and denormalization
│   ├── metrics.py                # Accuracy, precision, recall, F1, per-class metrics, confusion matrix
│   ├── visualization.py          # Sample grids, loss/accuracy curves, confusion matrices, prediction grids
│   ├── reproducibility.py        # Seed setting and hardware inspection
│   └── logger.py                 # Console & file structured logging
├── outputs/
│   ├── checkpoints/              # Saved model weights & training histories
│   ├── plots/                    # Loss/accuracy curves, confusion matrices, comparison charts
│   ├── predictions/              # Correctly classified & misclassified test sample grids
│   └── reports/                  # JSON evaluation summaries, logs, & comparison markdown report
├── tests/
│   ├── test_dataset.py
│   ├── test_models.py
│   ├── test_training.py
│   └── test_checkpoint.py
├── app.py                        # FastAPI inference server (/health, /predict, Swagger /docs)
├── config.py                     # Paths, CIFAR-10 constants, and TrainingConfig dataclass
├── main.py                       # Central CLI entry point
├── requirements.txt
├── README.md
├── INTERVIEW_PREPARATION.md
└── DEVELOPMENT_STATUS.md
```

---

## 6. Baseline CNN Architecture

Implemented in [models/baseline_cnn.py](models/baseline_cnn.py) (`814,826` trainable parameters):

- **Stage 1**: `Conv2d(3->32, 3x3, pad=1)` + `BN` + `ReLU` -> `Conv2d(32->32, 3x3, pad=1)` + `BN` + `ReLU` -> `MaxPool2d(2)` -> `Dropout2d(0.10)` -> `[B, 32, 16, 16]`
- **Stage 2**: `Conv2d(32->64, 3x3, pad=1)` + `BN` + `ReLU` -> `Conv2d(64->64, 3x3, pad=1)` + `BN` + `ReLU` -> `MaxPool2d(2)` -> `Dropout2d(0.15)` -> `[B, 64, 8, 8]`
- **Stage 3**: `Conv2d(64->128, 3x3, pad=1)` + `BN` + `ReLU` -> `Conv2d(128->128, 3x3, pad=1)` + `BN` + `ReLU` -> `MaxPool2d(2)` -> `Dropout2d(0.20)` -> `[B, 128, 4, 4]`
- **Classification Head**: `Flatten(2048)` -> `Linear(2048->256)` + `BN1d` + `ReLU` + `Dropout(0.30)` -> `Linear(256->10)`

---

## 7. Residual CNN Architecture

Implemented in [models/residual_block.py](models/residual_block.py) and [models/residual_cnn.py](models/residual_cnn.py) (`678,058` trainable parameters):

- **Custom `ResidualBlock`**:
  - Main path `F(x)`: `Conv3x3(stride) -> BN -> ReLU -> Dropout2d -> Conv3x3(stride=1) -> BN`
  - Shortcut path `S(x)`: `Identity()` when `in_channels == out_channels and stride == 1`; otherwise a `Conv1x1(stride) -> BN` projection shortcut.
  - Output: `ReLU(F(x) + S(x))` with runtime shape verification prior to element-wise addition.
- **Network Flow**:
  - **Stem**: `Conv2d(3->32, 3x3, stride=1, pad=1)` + `BN` + `ReLU` -> `[B, 32, 32, 32]`
  - **Stage 1**: `ResidualBlock(32->32, stride=1, dropout=0.05)` -> `[B, 32, 32, 32]`
  - **Stage 2**: `ResidualBlock(32->64, stride=2, dropout=0.10)` (projection) + `ResidualBlock(64->64, stride=1, dropout=0.10)` (identity) -> `[B, 64, 16, 16]`
  - **Stage 3**: `ResidualBlock(64->128, stride=2, dropout=0.15)` (projection) + `ResidualBlock(128->128, stride=1, dropout=0.15)` (identity) -> `[B, 128, 8, 8]`
  - **Head**: `AdaptiveAvgPool2d((1, 1))` -> `Flatten(128)` -> `Dropout(0.30)` -> `Linear(128->10)`

---

## 8. Training Methodology

- **Loss Function**: `nn.CrossEntropyLoss()` (combines `LogSoftmax` and `NLLLoss` numerically stably for multi-class logits).
- **Optimizer**: `AdamW` (`lr=1.5e-3`, `weight_decay=1e-4`), chosen for adaptive per-parameter updates and decoupled weight decay that converge reliably within 12 epochs on CPU.
- **Learning Rate Scheduler**: `CosineAnnealingLR` (`T_max=12`, `eta_min=1e-5`) for smooth decay down to fine-tuning steps.
- **Gradient Clipping**: `clip_grad_norm_(max_norm=1.0)` for training stability.
- **Checkpointing**: Saves both `{model}_best.pth` (highest validation accuracy) and `{model}_latest.pth` (every epoch, enabling `--resume`) along with `{model}_history.json`.

---

## 9. Evaluation Methodology

Each model's best checkpoint is evaluated on the held-out `10,000`-image CIFAR-10 test set (`torch.no_grad()`):
- Computes test loss, top-1 accuracy, macro/weighted precision, recall, F1-score, per-class accuracy, and `10x10` confusion matrix.
- Exports confusion matrix heatmaps and grids of `16` correctly classified and `16` misclassified test images (sorted by highest wrong-class confidence, showing actual label, predicted label, and confidence).

---

## 10. Experimental Results

All metrics below are from actual execution on `CPU` (`torch 2.15.0+cpu`, `12` epochs, `batch_size=128`, `seed=42`):

### Baseline CNN
- **Total / Trainable Parameters**: `814,826`
- **Training Duration**: `1391.0s` (~23.2 min)
- **Final Train Accuracy**: `79.68%` (Loss: `0.5849`)
- **Best Validation Accuracy**: `83.38%` (Loss: `0.4717`, Epoch 12)
- **Test Accuracy**: **`83.09%`** | **Test Loss**: `0.4997` | **Macro F1**: `0.8293` | **Misclassified**: `1,691 / 10,000`

### Residual CNN
- **Total / Trainable Parameters**: `678,058` (`16.8%` fewer than Baseline)
- **Training Duration**: `2664.7s` (~44.4 min)
- **Final Train Accuracy**: `79.82%` (Loss: `0.5804`)
- **Best Validation Accuracy**: `82.08%` (Loss: `0.5105`, Epoch 12)
- **Test Accuracy**: **`81.86%`** | **Test Loss**: `0.5204` | **Macro F1**: `0.8181` | **Misclassified**: `1,814 / 10,000`

---

## 11. Model Comparison

| Metric | Baseline CNN | Residual CNN | Delta (Residual - Baseline) |
| --- | ---: | ---: | ---: |
| Total Parameters | 814,826 | 678,058 | -136,768 |
| Training Duration (s) | 1391.0 | 2664.7 | +1273.6 |
| Final Train Accuracy | 79.68% | 79.82% | +0.14% |
| Best Validation Accuracy | 83.38% | 82.08% | -1.30% |
| Test Accuracy | 83.09% | 81.86% | -1.23% |
| Test Loss | 0.4997 | 0.5204 | +0.0207 |
| Macro F1-Score | 0.8293 | 0.8181 | -0.0112 |

### Observations
- Under the fixed `12`-epoch `AdamW` budget, `BaselineCNN` achieved `1.23%` higher test accuracy (`83.09%` vs `81.86%`), while `ResidualCNN` used `16.8%` fewer parameters (`678,058` vs `814,826`) and achieved higher accuracy on **Cat** (`63.60%` vs `61.10%`, `+2.50%`) and **Ship** (`91.20%` vs `90.40%`, `+0.80%`).
- **Why did Baseline slightly outperform Residual at 12 epochs?**
  1. `BaselineCNN` uses a `2048 -> 256` dense FC layer that rapidly fits spatial combinations within 12 epochs, whereas `ResidualCNN` uses `AdaptiveAvgPool2d(1)` down to `128` features with `Dropout2d` inside residual blocks—which acts as stronger regularization and converges more gradually.
  2. Residual networks benefit most when trained deeper/wider and for longer schedules (e.g., `50–100` epochs with SGD + momentum on GPU), where skip connections prevent gradient degradation.

### Generated Visualizations
- Comparison Accuracy: [outputs/plots/comparison_accuracy.png](outputs/plots/comparison_accuracy.png)
- Comparison Loss: [outputs/plots/comparison_loss.png](outputs/plots/comparison_loss.png)
- Per-Class Accuracy: [outputs/plots/comparison_per_class_accuracy.png](outputs/plots/comparison_per_class_accuracy.png)
- Baseline Curves & Matrix: [baseline_loss_curve.png](outputs/plots/baseline_loss_curve.png), [baseline_accuracy_curve.png](outputs/plots/baseline_accuracy_curve.png), [baseline_confusion_matrix.png](outputs/plots/baseline_confusion_matrix.png)
- Residual Curves & Matrix: [residual_loss_curve.png](outputs/plots/residual_loss_curve.png), [residual_accuracy_curve.png](outputs/plots/residual_accuracy_curve.png), [residual_confusion_matrix.png](outputs/plots/residual_confusion_matrix.png)
- Predictions & Errors: [baseline_misclassified_predictions.png](outputs/predictions/baseline_misclassified_predictions.png), [residual_misclassified_predictions.png](outputs/predictions/residual_misclassified_predictions.png)

![Accuracy Comparison](outputs/plots/comparison_accuracy.png)
![Per-Class Comparison](outputs/plots/comparison_per_class_accuracy.png)

---

## 12. Installation Instructions & 13. Virtual Environment Setup

```powershell
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 14. Execution Commands

```powershell
# Show hardware summary, dataset classes, config, and model parameter counts
python main.py --mode info

# Train models
python main.py --mode train --model baseline
python main.py --mode train --model residual

# Resume training from latest checkpoint
python main.py --mode train --model residual --resume --epochs 20

# Evaluate models on CIFAR-10 test set
python main.py --mode evaluate --model baseline
python main.py --mode evaluate --model residual

# Generate comparison report and plots
python main.py --mode compare

# Run unit tests
pytest -v
```

---

## 15. Prediction Instructions (CLI, Streamlit UI & FastAPI)

### Interactive Streamlit Web Application
Start the Streamlit web interface (reuses the FastAPI `/predict` endpoint when running, or falls back directly to the saved checkpoints):
```powershell
streamlit run streamlit_app.py
```
1. **Upload an image**: Drag and drop or browse any local image (`JPG`, `JPEG`, `PNG`, `BMP`, `WEBP`, up to `10 MB`).
2. **Select a CNN model**:
   - **General Classifier (All Animals & Objects)** *(default)*: Pretrained `ResNet-18` across `1,000` ImageNet classes (`224 × 224` input) to recognize any real-world animal, dog/cat breed, vehicle, or everyday object.
   - **Baseline CNN**: Custom CNN trained from scratch on CIFAR-10 (`83.09%` test accuracy, `32 × 32` input).
   - **Residual CNN**: Custom Residual CNN trained from scratch on CIFAR-10 (`81.86%` test accuracy, `32 × 32` input).
3. **Click Predict**: View the predicted class, confidence percentage, Top-3 classes with scores, and execution time. Click **Upload another image** to test a new photo.
4. **Interpreting results**: Softmax scores indicate relative confidence across the selected model's classes, not a guarantee of correctness. For general real-world photos of any animal or object, use **General Classifier (All Animals & Objects)**.

### CLI Single-Image Prediction
```powershell
# Recommended (best-performing model: Baseline CNN, 83.09% test accuracy)
python main.py --mode predict --model baseline --image sample.jpg

# Or run inference with the Residual CNN (81.86% test accuracy)
python main.py --mode predict --model residual --image sample.jpg
```

### FastAPI Inference Server (Optional Extension)
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```
- Open Swagger UI in your browser at `http://127.0.0.1:8000/docs` to upload an image to `POST /predict` (defaults to `baseline`; pass `?model=residual` to switch models) or check `GET /health`.
- Supported image formats: `JPEG`, `PNG`, `BMP`, `WEBP` (max `10 MB`).

---

## 16. Output Directory Explanation

- `outputs/checkpoints/{baseline,residual}/`: `{model}_best.pth`, `{model}_latest.pth`, and `{model}_history.json`.
- `outputs/plots/`: Dataset sample grid, training/validation loss and accuracy curves, confusion matrices, and comparison charts.
- `outputs/predictions/`: Visual grids of correctly classified and misclassified test images with actual class, predicted class, and confidence.
- `outputs/reports/`: Training/evaluation logs, `{model}_eval.json`, `model_comparison.json`, and `model_comparison_report.md`.

---

## 17. Challenges Faced

1. **Slow Default CIFAR-10 Mirror**: `cs.toronto.edu` throttled downloads to ~35 KB/s; downloading the official MD5-verified archive (`cifar-10-python.tar.gz`) via mirror and extracting with `torchvision` resolved this cleanly.
2. **Epoch-1 Linear Initialization Scaling**: Initial `kaiming_normal_(mode='fan_out')` on `Linear(..., 10)` inflated initial logit variance (`Train Loss: 2.92`); switching `Linear` layers to `xavier_uniform_` normalized initial loss near `ln(10)` and improved Epoch-1 validation accuracy by +10.5%.
3. **CPU-Only Execution Budget**: Without CUDA, keeping Stage-1 spatial resolution at `32x32` in `ResidualCNN` nearly doubled epoch time relative to `BaselineCNN` (`~222s` vs `~116s`). Tuning Stage-1 depth (`1` block at `32x32`, `2` blocks at `16x16` and `8x8`) kept total training feasible on CPU.

---

## 18. Future Improvements

- Train for `50–100` epochs on GPU using `SGD` with cosine annealing, warmup, and `Mixup` / `CutMix` / `LabelSmoothing`.
- Add `RandomErasing` (Cutout) to training augmentations to improve robustness on occluded objects (especially `Cat`, `Bird`, `Dog`).
- Export the best checkpoint to ONNX / TorchScript for lower-latency FastAPI inference.
