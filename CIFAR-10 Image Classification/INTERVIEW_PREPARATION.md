# Technical Interview Preparation Guide – CIFAR-10 Image Classification

---

## A. Project Introduction

### 30-Second Explanation
"I built an end-to-end image classification pipeline on CIFAR-10 in PyTorch completely from scratch—no pretrained models. I implemented a reproducible data pipeline with normalization and spatial augmentation, built a 3-stage VGG-style Baseline CNN (`814K` parameters), and then built an improved Residual CNN (`678K` parameters) with custom `ResidualBlock` skip connections and Global Average Pooling. After training both models for 12 epochs under identical conditions, evaluating them on the 10,000-image test set, and serving predictions via both a CLI and a FastAPI endpoint, the Baseline achieved `83.09%` test accuracy and the Residual CNN achieved `81.86%` with `16.8%` fewer parameters."

### 2-Minute Explanation
"The goal was to solve 10-class image classification on CIFAR-10 (`60,000` `32x32` RGB images) using clean, modular PyTorch engineering.
First, I separated training and evaluation transforms so the `45,000` training images receive `RandomCrop(32, padding=4)` and `RandomHorizontalFlip`, while the `5,000` validation and `10,000` test images remain deterministic and zero-centered using CIFAR-10 channel statistics.
Second, I built `BaselineCNN`: three convolutional stages (`32 -> 64 -> 128` channels) with `BatchNorm2d`, `ReLU`, `MaxPool2d`, `Dropout2d`, and a `2048 -> 256 -> 10` dense classification head (`814,826` parameters).
Third, I built a reusable `Trainer` engine using `CrossEntropyLoss`, `AdamW`, `CosineAnnealingLR`, gradient clipping, and best/latest checkpointing with `--resume` support.
Fourth, as the mandatory architectural improvement, I implemented `ResidualBlock` from scratch with both identity shortcuts and `1x1` Conv+BatchNorm projection shortcuts whenever channel count or stride changes, and assembled `ResidualCNN` using Global Average Pooling (`678,058` parameters).
Interestingly, under a fixed 12-epoch CPU training budget, `BaselineCNN` reached `83.09%` test accuracy vs `81.86%` for `ResidualCNN`, though `ResidualCNN` used `16.8%` fewer parameters and outperformed on hard classes like `Cat` (`+2.50%`) and `Ship` (`+0.80%`). I documented that honest finding, generated confusion matrices and high-confidence error grids, verified 13 `pytest` unit tests, and wrapped inference in a FastAPI app."

### Detailed Technical Walkthrough
- **Data Pipeline**: Two `CIFAR10` dataset objects share the downloaded files (`data/cifar-10-batches-py`) with a seeded `torch.randperm` `45k/5k` split so validation never leaks training augmentation. `DataLoader` uses `num_workers=0` and conditional `pin_memory` for Windows CPU/GPU safety.
- **Weight Initialization**: Conv layers use `kaiming_normal_(mode='fan_out', nonlinearity='relu')`, BatchNorm layers initialize `weight=1, bias=0`, and Linear layers use `xavier_uniform_` (fixing initial logit variance).
- **Training & Evaluation**: Both models ran `12` epochs (`batch_size=128`, `AdamW(lr=1.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR(eta_min=1e-5)`, `grad_clip=1.0`). Best checkpoints are evaluated on `10,000` test images with macro/weighted precision, recall, F1, per-class accuracy, confusion matrices, and top-confidence misclassifications.

---

## B. Dataset Questions

- **What is CIFAR-10?**
  A benchmark computer vision dataset of small `32x32` RGB natural images spanning 10 mutually exclusive object and animal classes.
- **How many images does it contain?**
  `60,000` total images (`50,000` official training images + `10,000` test images), with `6,000` images per class. In this project, the `50,000` training images are split into `45,000` train and `5,000` validation images.
- **What are its classes?**
  `Airplane`, `Automobile`, `Bird`, `Cat`, `Deer`, `Dog`, `Frog`, `Horse`, `Ship`, and `Truck`.
- **What is normalization?**
  Subtracting the dataset channel mean (`(0.4914, 0.4822, 0.4465)`) and dividing by the channel standard deviation (`(0.2470, 0.2435, 0.2616)`) per RGB channel. This zero-centers inputs and equalizes feature scale, keeping activation distributions well-conditioned and accelerating gradient descent convergence.
- **Why use augmentation?**
  `RandomCrop(32, padding=4)` and `RandomHorizontalFlip(p=0.5)` artificially expand effective training diversity at zero labeling cost, teaching translation and horizontal-mirror invariance and reducing overfitting on a `45,000`-image dataset.

---

## C. CNN Questions

- **What is a CNN?**
  A Convolutional Neural Network is a neural architecture designed for grid-structured data (like images) that uses local receptive fields, weight sharing, and spatial downsampling to extract hierarchical features from edges/textures to semantic object parts.
- **What is convolution?**
  Sliding a small learnable kernel (e.g., `3x3`) across height and width, computing dot products between kernel weights and local image patches at each spatial location to produce a feature map.
- **What is a filter?**
  A learned 3D tensor of weights (`in_channels x kH x kW`) that detects a specific visual pattern (e.g., vertical edges, fur texture, wheel curves). A layer with `64` filters outputs `64` feature maps.
- **What is pooling?**
  Spatial downsampling (e.g., `MaxPool2d(2, 2)` takes the maximum value in each `2x2` window, halving height and width). It reduces computation, increases the receptive field of deeper layers, and adds slight local translation invariance.
- **What is BatchNorm?**
  Batch Normalization normalizes layer activations per channel across each mini-batch (`(x - mu) / sqrt(var + eps)`), then applies learnable scale (`gamma`) and shift (`beta`). It stabilizes internal activation distributions, allows higher learning rates, and provides mild regularization.
- **What is Dropout?**
  Randomly zeroing a fraction of activations during training (`Dropout` for dense vectors, `Dropout2d` for entire feature maps) and scaling appropriately. It prevents co-adaptation of neurons/channels and reduces overfitting.
- **What is a classification head?**
  The final layers that convert spatial feature maps into class logits—either flattening + dense `Linear` layers (`BaselineCNN`: `2048 -> 256 -> 10`) or Global Average Pooling + `Linear` (`ResidualCNN`: `128 -> 10`).

---

## D. Training Questions

- **What is forward propagation?**
  Passing an input batch `[B, 3, 32, 32]` sequentially through the network layers to compute predicted class logits `[B, 10]` and the scalar loss against ground-truth labels.
- **What is backpropagation?**
  Applying the chain rule from the scalar loss backward through the computation graph (`loss.backward()`) to compute the gradient of the loss with respect to every trainable parameter.
- **What is `CrossEntropyLoss`?**
  It combines `LogSoftmax` and Negative Log-Likelihood Loss (`-log(p_true_class)`), penalizing confident wrong predictions heavily and providing clean gradients (`softmax(logits) - one_hot(y)`) for multi-class classification.
- **What is an optimizer?**
  An algorithm that updates model weights using computed gradients. I used **AdamW**, which combines adaptive per-parameter first/second moment estimates (Adam) with **decoupled weight decay** (`1e-4`), converging smoothly within 12 epochs.
- **What is a learning rate?**
  The step-size multiplier controlling how far parameters move opposite the gradient on each update (`1.5e-3` initially here). Too high causes divergence; too low stalls convergence.
- **What is a scheduler?**
  A policy that adjusts the learning rate during training. I used `CosineAnnealingLR` to smoothly decay the LR from `1.5e-3` down to `1e-5` over 12 epochs, enabling fast initial learning and precise late-epoch convergence.
- **What is overfitting?**
  When a model memorizes training examples (high train accuracy, rising validation loss / falling validation accuracy). We combat it via data augmentation, BatchNorm, Dropout, weight decay, and selecting the checkpoint with best validation accuracy.

---

## E. Residual Network Questions

- **What is a residual block?**
  A building block where two convolutions learn the **residual mapping** `F(x)` rather than the full target mapping, adding the input shortcut `S(x)` before the final activation: `H(x) = ReLU(F(x) + S(x))`.
- **What is a skip connection?**
  A direct bypass path (`Identity()` when dimensions match, or `1x1 Conv + BN` projection when stride or channel count changes) that carries earlier feature maps directly to a deeper layer's output.
- **Why do we need residual learning?**
  In plain deep networks, gradients shrink or distort as they pass through many nonlinear layers, causing optimization degradation even on the training set. Residual learning gives gradients a direct additive path (`d(F(x)+x)/dx = dF/dx + 1`), preventing vanishing gradients and making deeper networks easier to optimize.
- **How does it differ from a normal CNN?**
  A normal CNN feeds each layer's output strictly into the next (`y = F(x)`), whereas a Residual CNN preserves direct additive identity/projection paths (`y = F(x) + S(x)`) across blocks and typically pairs them with Global Average Pooling instead of large dense FC layers.

---

## F. Evaluation Questions

- **What is accuracy?**
  Proportion of total test predictions that match the true label: `(TP + TN) / Total` (in multi-class, total correct / `10,000`). `BaselineCNN`: `83.09%`, `ResidualCNN`: `81.86%`.
- **What is precision?**
  Of all images predicted as class `c`, the fraction that actually belong to `c`: `TP_c / (TP_c + FP_c)`. High precision means few false alarms.
- **What is recall?**
  Of all true images of class `c`, the fraction the model correctly identified: `TP_c / (TP_c + FN_c)`. For balanced CIFAR-10 test classes (`1,000` each), per-class recall equals per-class accuracy.
- **What is F1-score?**
  The harmonic mean of precision and recall: `2 * (P * R) / (P + R)`, balancing false positives and false negatives (`Macro F1`: `0.8293` Baseline, `0.8181` Residual).
- **What is a confusion matrix?**
  A `10x10` matrix where row `i` is the actual class and column `j` is the predicted class. The diagonal shows correct predictions, while off-diagonal cells reveal systematic confusions—such as `Cat` vs `Dog` (`Cat` had the lowest class accuracy in both models: `61.1%` Baseline, `63.6%` Residual).
- **How do we identify misclassified images?**
  During test evaluation, compare `preds = logits.argmax(dim=1)` against ground-truth `labels`, filter `preds != labels`, compute `softmax` confidence for the predicted class, and sort descending by confidence to inspect the model's highest-confidence mistakes (`outputs/predictions/*_misclassified_predictions.png`).

---

## G. Project-Specific Questions

- **Why did you choose PyTorch?**
  Pythonic dynamic computation graphs, transparent `nn.Module` / `Dataset` / `DataLoader` abstractions, explicit training loop control (gradient clipping, custom checkpointing, LR scheduling), and seamless CPU/CUDA portability.
- **Why did you build CNN from scratch?**
  To demonstrate first-principles understanding of convolution geometry, channel expansion, BatchNorm, Dropout, weight initialization, residual skip connections, and dimension matching rather than calling a black-box pretrained backbone.
- **Why did you choose a residual block?**
  Skip connections solve gradient degradation and allow deeper feature extraction without needing a parameter-heavy `2048 -> 256` dense FC layer—cutting total parameters by `16.8%` (`678,058` vs `814,826`).
- **What challenges did you face?**
  1. Training purely on CPU (`torch 2.15.0+cpu`) made full-resolution `32x32` Stage-1 convolutions relatively expensive (`~222s/epoch` for Residual vs `~116s/epoch` for Baseline), requiring careful Stage-1 sizing and `num_workers=0` on Windows.
  2. Applying `kaiming_normal_(mode='fan_out')` to the final `Linear(..., 10)` layer initially caused overly large epoch-1 logits (`Train Loss: 2.92`), which I caught during smoke testing and fixed with `xavier_uniform_`.
  3. Under a fixed 12-epoch budget, `ResidualCNN` trailed `BaselineCNN` by `1.23%` (`81.86%` vs `83.09%`) because Global Average Pooling + internal `Dropout2d` regularizes strongly and converges more slowly than a 256-unit FC head in short runs—though it beat Baseline on `Cat` (`+2.5%`) and `Ship` (`+0.8%`).
- **How did you improve the model (and what would you change next)?**
  Introduced custom `ResidualBlock` skip connections + `1x1` projection shortcuts + Global Average Pooling + `xavier_uniform_` linear init. Next, on a GPU with a 60–100 epoch budget, I would remove or reduce `Dropout2d` inside residual blocks, widen channels (`64->128->256->512`), and add Mixup/Cutout + label smoothing.
- **What would you do differently in production?**
  Export the trained model to ONNX/TorchScript for faster CPU inference, add model warm-up caching on FastAPI startup (instead of reloading weights per request), enforce stricter image validation/rate limiting, log prediction drift metrics, and containerize with Docker.
