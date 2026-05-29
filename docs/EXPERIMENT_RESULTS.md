# 📋 Experiment Results

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions  
**Author:** Your Name | **Date:** _____________ | **Dataset:** Plant Village (10 classes)

---

## 1. Experimental Setup

| Item | Value |
|------|-------|
| Framework | Ultralytics YOLOv8 |
| Models tested | YOLOv8n, YOLOv8s |
| Dataset | Plant Village (10 disease classes) |
| Image size | 640 × 640 |
| Optimizer | AdamW |
| Learning rate | 1e-3 (cosine decay) |
| Epochs | 100 |
| Batch size | 16 |
| Augmentation library | Albumentations |
| Hardware | _____________ |
| Training time | _____________ |

---

## 2. Main Results — Clean Test Set

> Fill after running: `python src/evaluate.py --compare-all`

| Experiment | mAP@50 ↑ | mAP@50-95 ↑ | Precision ↑ | Recall ↑ | F1 ↑ | ms/img ↓ |
|---|---|---|---|---|---|---|
| YOLOv8n Baseline | — | — | — | — | — | — |
| YOLOv8n Augmented | — | — | — | — | — | — |
| YOLOv8s Baseline | — | — | — | — | — | — |
| YOLOv8s Augmented | — | — | — | — | — | — |

**Best model (mAP@50):** ___________  
**Best model (inference speed):** ___________

---

## 3. Robustness Results — Per Condition

> Fill after running: `python src/robustness_testing.py --compare yolov8n_baseline yolov8n_augmented`

### 3.1 mAP@50 per Degradation Condition

| Condition | YOLOv8n Baseline | YOLOv8n Augmented | Δ (Aug−Base) | YOLOv8s Baseline | YOLOv8s Augmented |
|---|---|---|---|---|---|
| Clean | — | — | — | — | — |
| Gaussian Blur | — | — | — | — | — |
| Motion Blur | — | — | — | — | — |
| Gaussian Noise | — | — | — | — | — |
| Low Light | — | — | — | — | — |
| Shadow | — | — | — | — | — |
| Rotation | — | — | — | — | — |
| Occlusion | — | — | — | — | — |
| Complex BG | — | — | — | — | — |
| **Robustness Score** | — | — | — | — | — |

### 3.2 Recall per Degradation Condition

| Condition | YOLOv8n Base | YOLOv8n Aug | YOLOv8s Base | YOLOv8s Aug |
|---|---|---|---|---|
| Clean | — | — | — | — |
| Gaussian Blur | — | — | — | — |
| Motion Blur | — | — | — | — |
| Gaussian Noise | — | — | — | — |
| Low Light | — | — | — | — |
| Shadow | — | — | — | — |
| Rotation | — | — | — | — |
| Occlusion | — | — | — | — |
| Complex BG | — | — | — | — |

---

## 4. Benchmark Results

> Fill after running: `python src/benchmark.py --all`

| Experiment | Size (MB) | Mean ms/img | FPS | p95 Latency (ms) |
|---|---|---|---|---|
| YOLOv8n Baseline | — | — | — | — |
| YOLOv8n Augmented | — | — | — | — |
| YOLOv8s Baseline | — | — | — | — |
| YOLOv8s Augmented | — | — | — | — |

**Real-time capable (>30 FPS):** ___________

---

## 5. Per-Class Results (YOLOv8n Augmented — Best Model)

| Class | Precision | Recall | mAP@50 | Instances |
|---|---|---|---|---|
| Healthy | — | — | — | — |
| Bacterial Spot | — | — | — | — |
| Early Blight | — | — | — | — |
| Late Blight | — | — | — | — |
| Leaf Mold | — | — | — | — |
| Septoria Leaf Spot | — | — | — | — |
| Spider Mites | — | — | — | — |
| Target Spot | — | — | — | — |
| TYLCV | — | — | — | — |
| Mosaic Virus | — | — | — | — |
| **Mean (mAP@50)** | — | — | — | — |

---

## 6. Key Findings

1. **Finding 1:** ___________
2. **Finding 2:** ___________
3. **Finding 3:** ___________

**Most challenging condition for all models:** ___________  
**Most impactful augmentation type:** ___________  
**Recommended deployment model:** ___________

---

## 7. Generated Plots

| Plot | Path | Description |
|------|------|-------------|
| Training curves | `plots/yolov8n_augmented_training_curves.png` | Loss and mAP over epochs |
| Confusion matrix | `plots/yolov8n_augmented_confusion_matrix.png` | Per-class detection errors |
| Robustness heatmap | `plots/robustness/robustness_heatmap.png` | Performance across conditions |
| Augmentation comparison | `plots/comparisons/augmentation_comparison.png` | Baseline vs augmented per condition |
| Radar chart | `plots/comparisons/radar_chart.png` | Multi-metric comparison |
| Speed-accuracy tradeoff | `results/comparison/accuracy_speed_tradeoff.png` | FPS vs mAP scatter |

---

*Data populated automatically by `experiment_runner.py`. See `reports/` for JSON summaries.*
