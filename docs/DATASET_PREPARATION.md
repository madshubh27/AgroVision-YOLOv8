# 📦 Dataset Preparation Guide

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions  
**Version:** 1.0 | Last updated: 2026

---

## Table of Contents

1. [Overview](#overview)
2. [Required Folder Structure](#required-folder-structure)
3. [Dataset Sources](#dataset-sources)
4. [Step-by-Step Preparation](#step-by-step-preparation)
5. [Script Reference](#script-reference)
6. [Google Colab Instructions](#google-colab-instructions)
7. [Verification Checklist](#verification-checklist)
8. [Common Issues & Fixes](#common-issues--fixes)

---

## Overview

This guide walks through every stage of preparing a plant disease dataset for YOLOv8 training. The pipeline transforms a raw labelled dataset into a verified, preprocessed, augmented, and split-ready dataset.

```
Raw Images + Labels
        │
        ▼
  [split_dataset.py]  ──► train / val / test folders
        │
        ▼
  [preprocess.py]     ──► resize, CLAHE, denoise
        │
        ▼
  [augment.py]        ──► 8 augmentation strategies × N copies
        │
        ▼
  [verify_dataset.py] ──► integrity check + report
        │
        ▼
  YOLOv8 Training  🚀
```

---

## Required Folder Structure

### Input (raw data)

```
data/raw/
├── images/
│   ├── leaf_001.jpg
│   ├── leaf_002.jpg
│   └── ...
└── labels/
    ├── leaf_001.txt      ← YOLO format
    ├── leaf_002.txt
    └── ...
```

### YOLO Label Format

Each `.txt` file contains one row per bounding box:

```
<class_id> <x_center> <y_center> <width> <height>
```

- All values are **normalised to [0, 1]** relative to image dimensions.
- `class_id` is a zero-based integer (matches `configs/dataset.yaml`).

**Example:**
```
0 0.5234 0.4812 0.1823 0.2145
3 0.7102 0.3340 0.0980 0.1200
```

### Output (after preparation)

```
datasets/
├── train/
│   ├── images/   ← preprocessed + augmented
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

---

## Dataset Sources

| Dataset | Classes | Images | Format | Link |
|---------|---------|--------|--------|------|
| PlantVillage | 38 | 54,306 | Classification | [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) |
| PlantDoc | 27 | 2,598 | Detection (boxes) | [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset) |
| Roboflow Plant Disease | 10–30 | Varies | YOLO ready | [Roboflow](https://roboflow.com/datasets) |
| PDDB (Plant Disease Database) | 20+ | 10,000+ | Mixed | [arXiv](https://arxiv.org) |

> **Recommendation for this research:** Use the PlantDoc detection dataset from Roboflow, exported directly in **YOLOv8 format**. This gives you pre-annotated bounding boxes and a ready-to-use class mapping.

---

## Step-by-Step Preparation

### Step 0 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 1 — Download and place raw data

```bash
# Using Roboflow CLI (recommended)
pip install roboflow
```

```python
from roboflow import Roboflow
rf   = Roboflow(api_key="YOUR_API_KEY")
proj = rf.workspace("YOUR_WORKSPACE").project("plant-disease")
ds   = proj.version(1).download("yolov8", location="data/raw")
```

Or manually:
```bash
# Place images in data/raw/images/
# Place YOLO labels in data/raw/labels/
```

### Step 2 — Split the dataset

```bash
python src/split_dataset.py \
    --source data/raw \
    --dest   datasets \
    --train  0.70 \
    --val    0.20 \
    --test   0.10 \
    --seed   42
```

**Output:** `datasets/split_report.csv` — lists every file and its assigned split.

### Step 3 — Preprocess images

Apply letterbox resizing, CLAHE, and optional denoising:

```bash
# Preprocess training split
python src/preprocess.py \
    --input   datasets/train \
    --output  data/processed/train \
    --imgsz   640 \
    --clahe

# Preprocess validation split (CLAHE only — no augmentation)
python src/preprocess.py \
    --input   datasets/val \
    --output  data/processed/val \
    --imgsz   640 \
    --clahe

# Preprocess test split (minimal — just resize)
python src/preprocess.py \
    --input   datasets/test \
    --output  data/processed/test \
    --imgsz   640
```

> ⚠ **Important:** Only augment the **training split**. Validation and test sets must remain unaugmented to give a fair benchmark.

### Step 4 — Augment the training data

```bash
python src/augment.py \
    --input   data/processed/train \
    --output  data/augmented \
    --level   medium \
    --copies  4
```

This generates **4 augmented copies** per original image, quadrupling your effective dataset size.

### Step 5 — Verify dataset integrity

```bash
python src/verify_dataset.py \
    --data   configs/dataset.yaml \
    --splits train val test
```

Check `results/verification_report.csv` for any flagged issues.

### Step 6 — Update dataset.yaml

Edit `configs/dataset.yaml` to point at your final processed+augmented data:

```yaml
path:  ../data/augmented   # or data/processed if not augmenting
train: images
val:   ../data/processed/val/images
test:  ../data/processed/test/images
nc:    10
names:
  0: Healthy
  1: Bacterial Spot
  # ... etc
```

### Step 7 — Visualize (optional but recommended)

```bash
python src/visualize.py \
    --folder   data/processed/train \
    --aug-dir  data/augmented \
    --names    configs/dataset.yaml \
    --output   results/viz \
    --sample   8
```

---

## Script Reference

| Script | Purpose | Key Flags |
|--------|---------|-----------|
| `split_dataset.py` | 70/20/10 train-val-test split | `--train`, `--val`, `--test`, `--seed` |
| `preprocess.py` | Resize, CLAHE, denoise | `--imgsz`, `--clahe`, `--denoise` |
| `augment.py` | 8-strategy augmentation | `--level`, `--copies` |
| `verify_dataset.py` | Integrity checks | `--data`, `--splits` |
| `visualize.py` | Comparison plots | `--folder`, `--aug-dir`, `--sample` |

---

## Google Colab Instructions

```python
# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Install dependencies
!pip install -r requirements.txt

# Run from project root
import os
os.chdir('/content/drive/MyDrive/plant-disease-yolov8')

# Split
!python src/split_dataset.py \
    --source /content/drive/MyDrive/raw_data \
    --dest   /content/datasets

# Preprocess
!python src/preprocess.py \
    --input  /content/datasets/train \
    --output /content/processed/train \
    --imgsz  640 --clahe

# Augment
!python src/augment.py \
    --input  /content/processed/train \
    --output /content/augmented \
    --level  heavy --copies 5

# Verify
!python src/verify_dataset.py --data configs/dataset.yaml

# Visualize
!python src/visualize.py \
    --folder  /content/processed/train \
    --aug-dir /content/augmented \
    --output  /content/results/viz
```

> 💡 **Colab Tip:** Use `/content/` for temporary storage and save final outputs back to Google Drive.

---

## Verification Checklist

Before starting training, confirm:

- [ ] All images decode without errors (`verify_dataset.py` passes)
- [ ] Every image has a corresponding label file
- [ ] No label has out-of-range values (class_id, coordinates)
- [ ] Train/val/test splits are non-overlapping (`split_report.csv`)
- [ ] `dataset.yaml` paths are correct and accessible
- [ ] Class distribution is roughly balanced (or noted as imbalanced)
- [ ] Sample augmented images look realistic (`results/viz/`)
- [ ] Bounding boxes remain correctly positioned after augmentation

---

## Common Issues & Fixes

| Problem | Likely Cause | Fix |
|---------|-------------|-----|
| `FileNotFoundError: images/` | Wrong `--source` path | Use absolute paths |
| `cv2.error` on image load | Corrupt JPEG | Run `verify_dataset.py` first |
| Bounding boxes outside image | Labels from different resolution | Re-export dataset at 640px |
| Class distribution very skewed | Dataset imbalance | Increase `--copies` for minority classes |
| `albumentations` import error | Not installed | `pip install albumentations` |
| Slow denoising | NL-Means is CPU intensive | Remove `--denoise` flag |
| Empty label files | Background-only images | Expected; OK for training |

---

*For augmentation strategy details, see [AUGMENTATION_STRATEGY.md](AUGMENTATION_STRATEGY.md).*
