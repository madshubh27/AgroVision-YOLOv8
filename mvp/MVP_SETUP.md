# 🛠️ MVP Setup & Structure Guide

This document describes how to configure, run, and understand the **Minimal Working Prototype (MVP)** for the YOLOv8 Plant Disease Detection project.

---

## 📁 MVP Directory Architecture

The MVP codebase is self-contained inside the `mvp/` folder to isolate initial experimentation from the full research pipeline:

```
mvp/
├── dataset/                  # YOLO formatted dataset (auto-generated)
│   ├── dataset.yaml          # Dataset configuration linking images & labels
│   ├── train/                # 80% split (images & labels folders)
│   ├── val/                  # 10% split (images & labels folders)
│   └── test/                 # 10% split (images & labels folders)
│
├── outputs/                  # Holds predicted outputs and visual previews
│   ├── annotations_preview.jpg
│   └── prediction_*.jpg      # Annotated results from test images
│
├── runs/                     # YOLOv8s training logs and weights (best.pt)
│
├── setup_dataset.py          # Auto-generates dataset (simulated / real)
├── dataset_check.py          # Verification suite for data and labels
├── train.py                  # Tiny fine-tuning module
├── predict.py                # Visual inference module
└── test_pipeline.py          # End-to-end pipeline verification test
```

---

## 🚀 Step 1: Virtual Environment Setup

Ensure you have your environment initialized and packages installed:

```bash
# Navigate to project root
cd "/Users/subhanshusingh/reserch project"

# Activate the virtual environment
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

---

## 📊 Step 2: Choose Your Dataset Strategy

The `setup_dataset.py` script automatically configures the dataset using one of the three strategies:

### Strategy A: Use Existing PlantVillage dataset (Recommended if downloaded)
Point the setup script to your local PlantVillage directory:
```bash
python mvp/setup_dataset.py --source /path/to/your/PlantVillage
```

### Strategy B: Automatic project scanning
If you have data in the `datasets/raw` or `data` directories in this workspace, the script will automatically detect it:
```bash
python mvp/setup_dataset.py
```

### Strategy C: Synthetic Generation (Instant, guaranteed fallback)
If no local files are found, the script generates photorealistic leaves with simulated diseases so you can run the pipeline immediately:
```bash
python mvp/setup_dataset.py --synthetic-only
```

---

## 🔍 Step 3: Dataset Integrity Checks

Before launching training, run the checking script to ensure no format errors:

```bash
python mvp/dataset_check.py
```

This checks:
- Proper relative paths in `dataset.yaml`
- Correct bounding box scaling (coordinates must be `[0.0, 1.0]`)
- Overlap detection (ensures zero data leakage between Train/Val/Test splits)
- Generates `mvp/outputs/annotations_preview.jpg` containing a visual grid of labels

---

*For running the code, proceed to [QUICK_START.md](QUICK_START.md).*
