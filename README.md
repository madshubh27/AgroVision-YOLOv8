<div align="center">

# 🌿 Plant Disease Detection — YOLOv8

### Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?logo=data:image/svg+xml;base64,PHN2Zy8+&logoColor=black)](https://ultralytics.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20Ready-brightgreen)]()
[![IEEE](https://img.shields.io/badge/Target-IEEE%20Access-blue)]()

**An end-to-end deep learning pipeline for detecting plant diseases under challenging agricultural field conditions using YOLOv8 with a domain-aligned robustness augmentation framework.**

[📄 Paper Draft](#citation) · [🚀 Quick Start](#quick-start) · [🌐 Web App](#web-application) · [📊 Results](#results) · [🔬 Methodology](#methodology)

</div>

---

## 📌 Overview

Most plant disease detection systems are trained and evaluated on **clean, controlled-environment datasets** that fail to reflect real agricultural field conditions. This project addresses the **lab-to-field deployment gap** by:

- **Simulating 8 real-world agricultural degradations** (blur, shadow, noise, low-light, occlusion, rotation, complex backgrounds, motion blur)
- **Training YOLOv8n and YOLOv8s** on both clean and augmented datasets
- **Measuring robustness** with a normalized scoring framework across 9 condition types
- **Deploying** a full-featured Streamlit web application for live detection

> 🎯 **Research Hypothesis:** Models trained with domain-aligned augmentation achieve significantly higher mAP on degraded field images than models trained on clean data alone, while maintaining competitive accuracy on clean images.

---

## 🗂️ Project Structure

```
plant-disease-yolov8/
│
├── 📁 app/                     # Streamlit web application
│   ├── app.py                  # Main UI (launch: streamlit run app/app.py)
│   ├── uploads/                # Uploaded images (temp)
│   └── outputs/                # Annotated predictions
│
├── 📁 src/                     # Core Python modules
│   ├── config.py               # Central configuration & experiment registry
│   ├── train.py                # YOLOv8 training pipeline
│   ├── evaluate.py             # mAP, F1, inference speed evaluation
│   ├── inference.py            # Core detection engine (import this)
│   ├── image_predict.py        # CLI batch prediction
│   ├── webcam_detection.py     # Real-time camera detection
│   ├── robustness_testing.py   # 9-condition robustness framework
│   ├── benchmark.py            # Speed & accuracy benchmarking
│   ├── experiment_runner.py    # Full pipeline orchestrator
│   ├── augment.py              # Albumentations augmentation pipeline
│   ├── preprocess.py           # Image preprocessing utilities
│   ├── split_dataset.py        # Train/val/test split
│   ├── verify_dataset.py       # Dataset integrity checker
│   ├── plot_results.py         # Training curves, confusion matrix
│   └── visualize_results.py    # Robustness heatmap, radar chart
│
├── 📁 configs/                 # YAML configurations
│   └── dataset.yaml            # YOLOv8 dataset config (10 classes)
│
├── 📁 datasets/                # Data (not committed to git)
│   ├── train/images/ & labels/
│   ├── val/images/   & labels/
│   └── test/images/  & labels/
│
├── 📁 experiments/             # Training run outputs (auto-generated)
│   ├── yolov8n_baseline/
│   ├── yolov8n_augmented/
│   ├── yolov8s_baseline/
│   └── yolov8s_augmented/
│
├── 📁 models/weights/          # Best exported weights (.pt, .onnx)
├── 📁 results/                 # Evaluation CSVs, graphs, comparisons
├── 📁 paper/                   # Publication materials
│   ├── EVALUATION_REPORT.md
│   ├── figures/
│   └── tables/
│
├── 📁 presentation/            # Demo & presentation assets
├── 📁 scripts/                 # Utility scripts
│   ├── finalize_project.py     # One-command finalization
│   └── generate_report.py      # IEEE-style report generator
│
├── 📁 docs/                    # 11 documentation files
│   ├── DEPLOYMENT_GUIDE.md
│   ├── INFERENCE_WORKFLOW.md
│   ├── ROBUSTNESS_ANALYSIS.md
│   ├── TRAINING_GUIDE.md
│   └── ...
│
├── app.py → app/app.py         # Convenience symlink
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/plant-disease-yolov8.git
cd plant-disease-yolov8

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Prepare Dataset

```bash
# Option A: Use PlantVillage (recommended)
# Download from: https://www.kaggle.com/datasets/emmarex/plantdisease
# Unzip into datasets/raw/

# Split into train/val/test
python src/split_dataset.py --source datasets/raw/ --ratio 0.7 0.15 0.15

# Verify dataset integrity
python src/verify_dataset.py

# Run augmentation pipeline
python src/augment.py --copies 4
```

### 3. Train

```bash
# Train all 4 experiments (baseline + augmented × n + s)
python src/train.py --all --epochs 100

# Or one experiment
python src/train.py --experiment yolov8n_augmented --epochs 100
```

### 4. Evaluate & Benchmark

```bash
# Evaluate all trained models
python src/evaluate.py --compare-all

# Robustness test
python src/robustness_testing.py --compare yolov8n_baseline yolov8n_augmented

# Speed benchmark
python src/benchmark.py --all
```

### 5. Run Web App

```bash
# Copy best weights
cp experiments/yolov8n_augmented/weights/best.pt models/weights/

# Launch Streamlit UI
streamlit run app/app.py
# Open: http://localhost:8501
```

---

## 🌐 Web Application

The Streamlit app provides:

| Feature | Description |
|---------|-------------|
| 📤 Upload | Any leaf photo (JPG/PNG/WEBP) |
| 🔍 Detection | YOLOv8 inference with bounding boxes |
| 🎨 Visualisation | Side-by-side original vs. detected |
| 📊 Metrics | Confidence scores, inference time |
| 🔬 Info | Disease descriptions and treatment notes |
| ⬇️ Download | Save annotated image |
| 🌙 Dark/noisy | CLAHE + denoise preprocessing option |

**Demo mode** works immediately — upload any image to preview the full UI even without trained weights.

---

## 📊 Results

> Fill these tables with your experimental results after running `python scripts/finalize_project.py`

### Table I — Main Results (Clean Test Set)

| Model | Precision | Recall | F1 | **mAP@50** | mAP@50-95 | ms/img |
|-------|-----------|--------|----|------------|-----------|--------|
| YOLOv8n Baseline   | — | — | — | — | — | — |
| YOLOv8n Augmented  | — | — | — | **—** | — | — |
| YOLOv8s Baseline   | — | — | — | — | — | — |
| YOLOv8s Augmented  | — | — | — | **—** | — | — |

### Table II — Robustness Score (Field Conditions)

| Condition | YOLOv8n Base | YOLOv8n Aug | Improvement |
|-----------|-------------|-------------|-------------|
| Gaussian Blur  | — | — | — |
| Motion Blur    | — | — | — |
| Gaussian Noise | — | — | — |
| Low Light      | — | — | — |
| Shadow         | — | — | — |
| Rotation       | — | — | — |
| Occlusion      | — | — | — |
| Complex BG     | — | — | — |
| **Robustness Score** | — | — | **—** |

### Generated Figures

<!-- After training: replace paths with actual images -->
| mAP@50 Comparison | Robustness Heatmap | Radar Chart |
|---|---|---|
| `results/graphs/mAP50_comparison.png` | `plots/robustness/robustness_heatmap.png` | `results/graphs/radar_comparison.png` |

---

## 🔬 Methodology

### Research Design

```
2 × 2 Factorial Experiment
    ┌──────────────┬─────────────────────────────┐
    │              │   Clean Data  │ Augmented    │
    ├──────────────┼───────────────┼─────────────┤
    │ YOLOv8n (3M) │  H1 Baseline  │ H2 Augmented│
    │ YOLOv8s (11M)│  H3 Larger    │ H4 Combined │
    └──────────────┴───────────────┴─────────────┘
```

**Hypotheses:**
- **H1:** Baseline accuracy on PlantVillage clean test set
- **H2:** Augmentation improves field robustness (+15–25% mAP under conditions)
- **H3:** Larger model doesn't solve deployment gap (architecture ≠ robustness)
- **H4:** Best field performance: augmented data + appropriate model size

### Augmentation Pipeline (8 Conditions)

| Condition | Simulation | Severity Levels |
|-----------|-----------|-----------------|
| Gaussian Blur  | `albumentations.GaussianBlur(blur_limit=(7,25))` | 3 |
| Motion Blur    | `albumentations.MotionBlur(blur_limit=15)` | 3 |
| Gaussian Noise | `albumentations.GaussNoise(var_limit=(50,200))` | 3 |
| Low Light      | HSV + gamma + brightness reduction | 3 |
| Shadow         | Diagonal band overlay | 3 |
| Rotation       | ±30° with bbox-aware transform | 3 |
| Occlusion      | Random rectangular patch | 3 |
| Complex BG     | Texture replacement | 3 |

### Robustness Score Formula

```
Robustness Score = mean(mAP50 across degraded conditions)
                 / mAP50 on clean test
```

A score of 1.0 = perfect robustness. Target: > 0.80 for field deployment.

---

## 🏗️ Technical Architecture

```
Input Image
    │
    ▼
CSPNet Backbone → Multi-scale features [P3, P4, P5]
    │
    ▼
PANet Neck → Fused feature pyramid
    │
    ▼
Decoupled Head → {Classification | Regression}
    │
    ▼
Anchor-free box decoding
    │
    ▼
NMS (conf=0.25, IoU=0.45)
    │
    ▼
Detection results: [(class, conf, x1,y1,x2,y2), ...]
```

---

## 🌾 Dataset

**PlantVillage Dataset** — 54,305 images, 38 disease classes  
*Subset used: 10 tomato disease + healthy classes*

```
Source : https://www.kaggle.com/datasets/emmarex/plantdisease
Classes: 10 (Healthy + 9 diseases)
Split  : 70% train / 15% val / 15% test
Format : YOLOv8 (YOLO txt labels, normalized coordinates)
```

| Class | Count (est.) |
|-------|-------------|
| Healthy | ~2,000 |
| Bacterial Spot | ~2,127 |
| Early Blight | ~1,000 |
| Late Blight | ~1,900 |
| Leaf Mold | ~952 |
| Septoria Leaf Spot | ~1,771 |
| Spider Mites | ~1,676 |
| Target Spot | ~1,404 |
| TYLCV | ~5,357 |
| Mosaic Virus | ~373 |

---

## 🔮 Future Improvements

- [ ] Multi-crop support (maize, rice, wheat disease)
- [ ] Mobile deployment (TFLite INT8 on Android)
- [ ] Raspberry Pi / Jetson Nano edge deployment
- [ ] Domain adaptation with real field images (contrastive learning)
- [ ] Severity grading (mild/moderate/severe) as auxiliary task
- [ ] Treatment recommendation chatbot integration
- [ ] Cloud REST API with FastAPI + Docker

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md) | Local, Colab, Docker setup |
| [INFERENCE_WORKFLOW.md](docs/INFERENCE_WORKFLOW.md) | YOLOv8 pipeline explanation |
| [TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) | Hyperparameter tuning guide |
| [ROBUSTNESS_ANALYSIS.md](docs/ROBUSTNESS_ANALYSIS.md) | Lab-to-field gap theory |
| [APPLICATION_USAGE.md](docs/APPLICATION_USAGE.md) | Web app user guide |
| [AUGMENTATION_STRATEGY.md](docs/AUGMENTATION_STRATEGY.md) | Augmentation pipeline |
| [EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md) | Results tables template |
| [PERFORMANCE_BENCHMARKS.md](docs/PERFORMANCE_BENCHMARKS.md) | Speed/accuracy benchmarks |
| [DATASET_PREPARATION.md](docs/DATASET_PREPARATION.md) | Data pipeline guide |
| [MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md) | YOLOv8n vs YOLOv8s analysis |
| [RESULTS_ANALYSIS.md](docs/RESULTS_ANALYSIS.md) | Statistical analysis guide |

---

## 🛠️ Requirements

```
Python     >= 3.9
torch      >= 2.0
ultralytics>= 8.2
opencv     >= 4.8
streamlit  >= 1.28
albumentations >= 1.3
```

See [requirements.txt](requirements.txt) for full list.

---

## 🙏 Acknowledgements

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [PlantVillage Dataset](https://plantvillage.psu.edu/)
- [Albumentations](https://albumentations.ai/)

---

## 📝 Citation

```bibtex
@article{yourname2026plant,
  title   = {Enhancing {YOLOv8} Plant Disease Detection Under
             Real-World Agricultural Conditions},
  author  = {Your Name},
  journal = {IEEE Access},
  year    = {2026},
  volume  = {},
  pages   = {},
  doi     = {}
}
```

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
  Made with ❤️ for agricultural AI research<br>
  <sub>YOLOv8 · PyTorch · OpenCV · Streamlit · Albumentations</sub>
</div>
