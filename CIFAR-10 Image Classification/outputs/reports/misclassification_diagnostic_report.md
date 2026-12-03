# Diagnostic Report: Why Real-World Dog Photos Can Misclassify as Cat (CIFAR-10 CNN)

## 1. Executive Summary

An end-to-end audit of the training, evaluation, and inference pipelines confirmed that **there is no preprocessing bug, class-index mismatch, or checkpoint loading error** in the codebase.

Instead, predicting `Cat` (`71.15%`), `Frog` (`15.90%`), `Dog` (`6.44%`) on an uploaded real-world dog photograph is caused by **four structural factors inherent to CIFAR-10 (`32×32`) models**:
1. **In-distribution Cat vs. Dog confusion** (even on native `32×32` CIFAR-10 test images, `Cat` and `Dog` are the #1 confused pair).
2. **Extreme visual information loss (>99.6% pixel loss)** when resizing high-resolution photographs down to `32 × 32` (`1,024` pixels).
3. **Domain & framing shift** (real-world close-up portraits, bokeh, and green/natural backgrounds vs. CIFAR-10's centered web thumbnails, causing outdoor backgrounds to trigger `Frog` or `Deer`).
4. **Aspect-ratio squishing** when non-square photographs are directly resized with `Resize((32, 32))` without optional square center-cropping.

---

## 2. Pipeline Audit Verification

### A. Training vs. Inference Preprocessing ([utils/transforms.py](file:///d:/Ever%20Quint/CIFAR-10%20Image%20Classification/utils/transforms.py))
- **Validation / Test (`get_eval_transforms`)**:
  - `Resize(size=(32, 32), interpolation=bilinear, antialias=True)`
  - `ToTensor()` (scales `uint8 [0, 255]` RGB to `float32 [0.0, 1.0]`)
  - `Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))`
- **Inference (`get_inference_transforms`)**:
  - Identical `Resize(size=(32, 32), interpolation=bilinear, antialias=True)` -> `ToTensor()` -> `Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))`
  - Input converted explicitly via `pil_image.convert("RGB")` in `predict_pil_image()`, producing tensor shape `[1, 3, 32, 32]`.

### B. Class-Index Mapping ([config.py](file:///d:/Ever%20Quint/CIFAR-10%20Image%20Classification/config.py))
Verified exact match against `torchvision.datasets.CIFAR10.class_to_idx`:
- `0: Airplane`, `1: Automobile`, `2: Bird`, `3: Cat`, `4: Deer`, `5: Dog`, `6: Frog`, `7: Horse`, `8: Ship`, `9: Truck`.

### C. FastAPI Checkpoint Loading ([app.py](file:///d:/Ever%20Quint/CIFAR-10%20Image%20Classification/app.py), [training/evaluate.py](file:///d:/Ever%20Quint/CIFAR-10%20Image%20Classification/training/evaluate.py))
- `POST /predict` defaults to `model="baseline"`, loading `outputs/checkpoints/baseline/baseline_best.pth` (`epoch=12`, `best_val_acc=83.38%`, `test_acc=83.09%`) in `model.eval()` mode under `@torch.no_grad()`.

---

## 3. Empirical Evidence: In-Distribution vs. Real-World Photos

### A. Original CIFAR-10 Test Set (`32 × 32`)
From [baseline_eval.json](file:///d:/Ever%20Quint/CIFAR-10%20Image%20Classification/outputs/reports/baseline_eval.json) and [residual_eval.json](file:///d:/Ever%20Quint/CIFAR-10%20Image%20Classification/outputs/reports/residual_eval.json) (`1,000` test images per class):
- **Baseline CNN**:
  - `Dog (5)`: `780/1000` (`78.0%`) correct; **`91` misclassified as `Cat`** (#1 confusion), `34` `Deer`, `34` `Horse`, `32` `Bird`, `14` `Frog`.
  - `Cat (3)`: `611/1000` (`61.1%`) correct; **`162` misclassified as `Dog`**, `62` `Frog`, `50` `Deer`.
  - First 25 CIFAR-10 `Dog` test images: `17/25 (68%)` Baseline, `19/25 (76%)` Residual.
- **Residual CNN**:
  - `Dog (5)`: `767/1000` (`76.7%`) correct; **`106` misclassified as `Cat`**.
  - `Cat (3)`: `636/1000` (`63.6%`) correct; **`179` misclassified as `Dog`**.

### B. Real-World Dog & Cat Photographs Tested (`8` Public Images)

| Sample Image | True Class | Original Size | Baseline (`Resize 32×32`) | Baseline (`Center-Crop + Lanczos 32×32`) | Residual (`Resize 32×32`) |
| --- | --- | --- | --- | --- | --- |
| `dog_pytorch_hub` | Dog | `1546×1213` | **Dog** (`54.23%`) | Dog (`28.59%`) | **Dog** (`36.29%`) |
| `dog_tf_sample` (Labrador) | Dog | `700×577` | Horse (`53.13%`), Dog (`38.90%`) | **Dog** (`68.79%`) | **Dog** (`75.07%`) |
| `dog_golden_imagenet` | Dog | `300×500` | Bird (`46.38%`), Dog (`26.33%`), Frog (`22.51%`) | **Dog** (`48.46%`) | **Dog** (`44.53%`) |
| `dog_beagle` | Dog | `500×500` | Deer (`91.41%`) | Deer (`92.88%`) | Deer (`86.48%`) |
| `dog_husky` | Dog | `500×500` | **Cat** (`64.92%`), Dog (`19.10%`) | **Cat** (`60.13%`), Dog (`11.04%`) | **Cat** (`36.29%`), Dog (`30.89%`) |
| `cat_hf_sample` | Cat | `640×480` | **Cat** (`37.57%`), Dog (`34.06%`) | Automobile (`28.35%`) | Dog (`64.91%`), Cat (`32.68%`) |
| `cat_tabby_imagenet` | Cat | `335×500` | **Cat** (`52.03%`) | **Cat** (`59.53%`) | **Cat** (`70.24%`) |
| `cat_egyptian_imagenet` | Cat | `335×500` | **Cat** (`99.46%`) | **Cat** (`87.37%`) | **Cat** (`97.62%`) |

Key observations:
- On `dog_husky` (`500×500` square portrait, so **zero aspect distortion**), `BaselineCNN` predicted **`Cat: 64.92%` / `Dog: 19.10%`** — reproducing the exact behavior observed by the user. Once downsampled to `32×32`, pointed ears + fur patterns + tight portrait framing visually resemble CIFAR-10 `Cat` thumbnails.
- On `dog_golden_imagenet` (`300×500` portrait on grass), `Frog` scored `22.51%` because green outdoor textures at `32×32` resemble CIFAR-10 frog habitats.
- On rectangular photos (`dog_tf_sample` `700×577` and `dog_golden_imagenet` `300×500`), square center-cropping fixed `BaselineCNN`'s misclassification (`38.90% -> 68.79%` Dog, and `26.33% -> 48.46%` Dog).

---

## 4. UI Improvement Implemented (Preserving Training Parity)

Without altering the CNN architectures, checkpoints, or default `get_inference_transforms()` parity:
- Updated [streamlit_app.py](file:///d:/Ever%20Quint/CIFAR-10%20Image%20Classification/streamlit_app.py) to display the **actual `32 × 32` downsampled model input** alongside the uploaded photograph so users can directly see how much fine detail is lost at `32 × 32`.
- Added an optional **"Center-crop to square before resizing to 32×32"** toggle (`center_crop=False` by default) to prevent aspect-ratio squishing on wide/tall photographs.

---

## 5. Recommended Next Steps for Real-World Photo Accuracy

1. **Use `224 × 224` Transfer Learning for Real-World Photos**: Fine-tune a pretrained `ResNet-18` / `MobileNetV3` / `ConvNeXt` at `224 × 224` resolution (e.g., on Oxford-IIIT Pets or Stanford Dogs + ImageNet features) instead of a `32 × 32` CIFAR-10-only model.
2. **Train Longer with Stronger Augmentation**: On GPU, train `ResidualCNN` for `60–100` epochs with `RandomResizedCrop`, `ColorJitter`, `RandomErasing`, and `LabelSmoothing` to reduce `Cat`/`Dog` confusion.
3. **Confidence Calibration & Uncertainty Thresholding**: Apply temperature scaling on the validation set and display an `"Uncertain / Out-of-Domain"` warning when max softmax confidence is low or entropy is high.
