# 🏋️ Training Guide

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Project Architecture](#project-architecture)
3. [Training Workflow](#training-workflow)
4. [Hyperparameter Reference](#hyperparameter-reference)
5. [Avoiding Overfitting](#avoiding-overfitting)
6. [Improving Generalization](#improving-generalization)
7. [Hyperparameter Tuning](#hyperparameter-tuning)
8. [Google Colab Setup](#google-colab-setup)
9. [Monitoring Training](#monitoring-training)
10. [Common Issues](#common-issues)

---

## Prerequisites

```bash
# Install all dependencies
pip install -r requirements.txt

# Verify setup
python src/config.py

# Verify dataset is ready
python src/verify_dataset.py --data configs/dataset.yaml
```

Expected output from `config.py`:
```
Models configured:
  • yolov8n     YOLOv8 Nano  — fastest, edge-deployable (3.2M params)
  • yolov8s     YOLOv8 Small — balanced speed/accuracy (11.2M params)

Experiments registered:
  • yolov8n_baseline     [clean]
  • yolov8s_baseline     [clean]
  • yolov8n_augmented    [augmented]
  • yolov8s_augmented    [augmented]
```

---

## Project Architecture

```
src/
├── config.py          ← All hyperparameters, paths, experiment registry
├── train.py           ← Training pipeline (reads from config.py)
├── evaluate.py        ← Metrics: mAP, P, R, F1, inference time
├── predict.py         ← Inference on new images
└── plot_results.py    ← Loss curves, confusion matrix, bar charts
```

### Configuration-first Design

All parameters are defined **once** in `config.py`. Every script imports from it:

```python
# config.py controls everything
TRAIN_CFG.epochs         = 100
TRAIN_CFG.batch          = 16
TRAIN_CFG.lr0            = 1e-3
TRAIN_CFG.optimizer      = "AdamW"
TRAIN_CFG.patience       = 30     # early stopping
```

To change hyperparameters, edit `config.py` — not individual scripts.

---

## Training Workflow

### Step 1 — Run one experiment

```bash
# Train YOLOv8n on clean dataset (fastest, use to validate pipeline)
python src/train.py --experiment yolov8n_baseline

# Train YOLOv8n on augmented dataset
python src/train.py --experiment yolov8n_augmented

# Train YOLOv8s (larger model, slower but more accurate)
python src/train.py --experiment yolov8s_baseline
```

### Step 2 — Run all four experiments

```bash
# Trains all 4 experiments sequentially, saves comparison CSV
python src/train.py --run-all
```

### Step 3 — Evaluate

```bash
# Evaluate a single experiment
python src/evaluate.py --experiment yolov8n_baseline

# Compare baseline vs augmented
python src/evaluate.py --compare yolov8n_baseline yolov8n_augmented

# Evaluate all and generate leaderboard
python src/evaluate.py --compare-all
```

### Step 4 — Visualize

```bash
# All plots for one experiment
python src/plot_results.py --experiment yolov8n_baseline --all

# Cross-experiment comparison bar chart
python src/plot_results.py --compare-bar results/evaluation_summary.csv

# Accuracy vs speed tradeoff scatter
python src/plot_results.py --tradeoff results/evaluation_summary.csv
```

### Step 5 — Predict on new images

```bash
python src/predict.py \
    --experiment yolov8n_augmented \
    --source     datasets/test/images \
    --save

# Or on a single image
python src/predict.py \
    --experiment yolov8n_augmented \
    --source     path/to/leaf_photo.jpg
```

---

## Hyperparameter Reference

| Parameter | Default | Range | Effect |
|-----------|---------|-------|--------|
| `epochs` | 100 | 50–300 | More epochs → better fit (risk: overfit) |
| `batch` | 16 | 4–64 | Larger batch → smoother gradients, needs more RAM |
| `lr0` | 0.001 | 1e-4 – 1e-2 | Lower LR → more stable, slower convergence |
| `optimizer` | AdamW | SGD / Adam / AdamW | AdamW best for fine-tuning |
| `patience` | 30 | 10–50 | Early stopping threshold (0 = off) |
| `mosaic` | 1.0 | 0.0–1.0 | Mosaic augmentation probability |
| `weight_decay` | 5e-4 | 1e-5 – 1e-3 | L2 regularisation strength |
| `dropout` | 0.0 | 0.0–0.5 | Classifier head dropout |
| `cos_lr` | True | True/False | Cosine annealing (recommended) |
| `warmup_epochs` | 3 | 1–5 | Gradual LR ramp-up |

### YOLOv8 Model Variants

| Model | Params | Speed (ms) | Typical mAP | Best for |
|-------|--------|------------|-------------|----------|
| YOLOv8n | 3.2M | 0.99 | ~37 (COCO) | Edge/IoT deployment |
| YOLOv8s | 11.2M | 1.2 | ~45 (COCO) | Balanced — recommended |
| YOLOv8m | 25.9M | 2.1 | ~50 (COCO) | High accuracy research |
| YOLOv8l | 43.7M | 3.0 | ~53 (COCO) | Maximum accuracy |

---

## Avoiding Overfitting

Overfitting is when a model memorises training data and fails on new images.

### Signs of overfitting

- Training loss decreases but validation loss **stops decreasing or increases**
- Train mAP >> Val mAP (large gap)
- Model works on dataset but fails on real phone photos

### Anti-overfitting strategies used in this project

| Strategy | Where configured | Explanation |
|---------|-----------------|-------------|
| **Early stopping** | `TRAIN_CFG.patience = 30` | Stops training if val metric doesn't improve for 30 epochs |
| **Data augmentation** | `augment.py` | Prevents memorizing specific images |
| **Weight decay** | `TRAIN_CFG.weight_decay = 5e-4` | L2 penalty keeps weights small |
| **Dropout** | `TRAIN_CFG.dropout = 0.0` | Set to 0.1–0.3 if overfitting |
| **Mosaic** | `TRAIN_CFG.mosaic = 1.0` | Forces learning at multiple scales |
| **Label smoothing** | `TRAIN_CFG.label_smoothing = 0.0` | Set to 0.1 if classes are ambiguous |
| **Small model (YOLOv8n)** | `ModelConfig` | Fewer params → less capacity to overfit |

### Detecting overfit from curves

```python
# After training, check the loss curves
python src/plot_results.py --experiment yolov8n_baseline --curves
```

Look for:
- **Normal**: Both train and val loss decrease together
- **Overfit**: Val loss rises while train loss falls
- **Underfit**: Both losses plateau at high values (increase capacity/epochs)

---

## Improving Generalization

Generalization = how well the model performs on **never-seen** data, especially field images.

### The core research insight of this project

> Training on **augmented data** that simulates real conditions is more important than training longer or using a bigger model.

### Practical steps

1. **Use `--level heavy` augmentation** for maximum diversity:
   ```bash
   python src/augment.py --input datasets/train --output data/augmented --level heavy --copies 5
   ```

2. **Mix real and augmented images**: Point `dataset.yaml` to a folder containing both original and augmented images.

3. **Use MixUp**: Set `TRAIN_CFG.mixup = 0.2` for interpolating between samples.

4. **Test on degraded images**: Create a "hard test set" with manually blurred/darkened images to measure robustness.

5. **Transfer learning**: Always start from `yolov8n.pt` or `yolov8s.pt` (pretrained on COCO). Set `TRAIN_CFG.pretrained = True`.

6. **Longer warmup**: Increase `TRAIN_CFG.warmup_epochs = 5` when fine-tuning to avoid disrupting pretrained weights early.

---

## Hyperparameter Tuning

### Method 1 — Manual grid search (beginner friendly)

```python
# In config.py, create a list of configs to try:
LR_GRID   = [1e-4, 5e-4, 1e-3, 5e-3]
BATCH_GRID = [8, 16, 32]

# Then in terminal:
for lr in [0.0001, 0.001, 0.01]:
    python src/train.py --experiment yolov8n_baseline --lr $lr
```

### Method 2 — Ultralytics AutoTune

```python
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.tune(data="configs/dataset.yaml", epochs=50, iterations=20)
```

### Method 3 — Bayesian optimisation with Optuna

```python
import optuna
from ultralytics import YOLO

def objective(trial):
    lr  = trial.suggest_float("lr0", 1e-4, 1e-2, log=True)
    batch = trial.suggest_categorical("batch", [8, 16, 32])
    model = YOLO("yolov8n.pt")
    r = model.train(data="configs/dataset.yaml", epochs=30,
                    lr0=lr, batch=batch, verbose=False)
    return r.results_dict.get("metrics/mAP50(B)", 0)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)
print(study.best_params)
```

### Recommended tuning priority

1. **Learning rate** (most impactful)
2. **Batch size** (affects training stability)
3. **Augmentation level** (most impactful for robustness)
4. **Model size** (n → s → m)
5. **Mosaic/MixUp** probabilities

---

## Google Colab Setup

```python
# Cell 1 — Mount Drive and clone project
from google.colab import drive
drive.mount('/content/drive')

import os
os.chdir('/content/drive/MyDrive')
!git clone https://github.com/YOUR_USERNAME/plant-disease-yolov8.git
os.chdir('plant-disease-yolov8')

# Cell 2 — Install dependencies
!pip install -r requirements.txt

# Cell 3 — Set project root env var for config.py
import os
os.environ["PROJECT_ROOT"] = "/content/drive/MyDrive/plant-disease-yolov8"

# Cell 4 — Verify setup
!python src/config.py

# Cell 5 — Train
!python src/train.py --experiment yolov8n_augmented --epochs 100 --batch 32

# Cell 6 — Evaluate
!python src/evaluate.py --compare-all

# Cell 7 — Plot
!python src/plot_results.py --experiment yolov8n_augmented --all
```

> 💡 **Colab GPU Tips:**
> - Use **T4 GPU** (free tier) for YOLOv8n/s — sufficient for this project
> - Use **A100** (Colab Pro) for YOLOv8m/l or large datasets
> - Set `--batch 32` on T4 (16GB VRAM)
> - Set `--batch 8` if you get CUDA OOM errors

---

## Monitoring Training

### Via Terminal (real-time)

Ultralytics prints a progress table every epoch:
```
Epoch   GPU_mem   box_loss   cls_loss   dfl_loss   Instances   Size
1/100   2.1G      1.523      2.341      1.102      23          640
```

### Via results.csv

```python
import pandas as pd
df = pd.read_csv("experiments/yolov8n_baseline/results.csv")
print(df.tail(5)[["epoch", "metrics/mAP50(B)", "val/box_loss"]])
```

### Via TensorBoard (optional)

```bash
# Start TensorBoard
tensorboard --logdir experiments/

# Navigate to http://localhost:6006
```

---

## Common Issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `CUDA out of memory` | Batch too large | Reduce `--batch 8` |
| Training not starting | Missing dataset.yaml path | Update `configs/dataset.yaml` path field |
| mAP stays at 0 | Class IDs wrong in labels | Run `verify_dataset.py` |
| Very slow training | CPU only | Check `nvidia-smi` or set `--device 0` |
| Model not improving | LR too high or too low | Try `lr0=0.001` with cosine schedule |
| Huge val loss gap | Overfitting | Increase augmentation, reduce epochs |
| `best.pt` not found | Training crashed early | Resume: `--resume` flag |

---

*See [RESULTS_ANALYSIS.md](RESULTS_ANALYSIS.md) for interpreting your results.*  
*See [MODEL_COMPARISON.md](MODEL_COMPARISON.md) for comparing model variants.*
