# ⚠️ Limitations

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## 1. Dataset Limitations

### 1.1 Single-Crop Focus

This study uses the PlantVillage tomato subset (10 classes). Results may not
generalise to:
- Maize, wheat, rice, or cassava disease patterns
- Diseases with similar visual appearance across host species
- Multi-host diseases that manifest differently by crop variety

**Mitigation:** Architecture is modular — `dataset.yaml` and class count can be
changed to support any crop. Retraining on a new dataset requires only `train.py`.

### 1.2 Controlled-Capture Bias in Source Data

Even after augmentation, training images originate from PlantVillage's
**controlled-capture protocol**. The synthetic degradations are simulations, not
genuine field photographs. True field images exhibit:
- Combined degradations simultaneously (blur + noise + shadow at once)
- Variable leaf maturity and disease stage
- Geographic/cultivar-specific disease manifestation
- Background clutter from real farm environments (tools, irrigation, insects)

**Impact:** The Robustness Score measures performance on synthetically degraded
images, not on actual field images. Real-field accuracy may differ from reported
robustness scores.

### 1.3 Class Imbalance

PlantVillage is inherently imbalanced (TYLCV: ~5,357 images vs. Mosaic Virus: ~373).
Class-weighted loss is applied during training, but rare diseases may still
show lower recall in the final model.

### 1.4 Single Geographic Region

PlantVillage images were primarily collected in North America. Disease
manifestation varies by:
- Temperature and humidity (affects lesion colour, size)
- Cultivar genetics (resistant vs. susceptible varieties)
- Coexisting pathogens (multiple infections on one leaf)

---

## 2. Methodological Limitations

### 2.1 Synthetic Augmentation ≠ Real Field Images

The 8 augmentation conditions are designed to approximate field conditions
but are independent, sequentially applied transformations. In the field:
- Shadows and blur occur simultaneously
- Noise correlates with low-light conditions
- Occlusion patterns depend on planting density

A more realistic evaluation would use a **separate real field image dataset**
(e.g., iNaturalist crop disease images, AI Challenger Plant Disease dataset).

### 2.2 Annotation Quality

All annotations (bounding boxes) are derived from PlantVillage, which provides
full-image classification labels. Bounding box conversion was done
semi-automatically. Annotation quality issues:
- Bounding boxes may not tightly enclose lesion boundaries
- Multi-lesion images may have merged or missed boxes
- No severity grading in annotations (early vs. late stage)

### 2.3 Single Evaluation Metric Emphasis

mAP@50 is the primary metric. However:
- In agricultural practice, **recall** (not missing diseases) is more critical
  than precision (avoiding false alarms)
- mAP does not account for detection latency vs. disease severity tradeoff
- No user study was conducted to measure practical utility

### 2.4 No True Deployment Testing

The robustness framework tests on modified test images. No real-world deployment
testing was conducted:
- No farmer user study
- No field trial with live detection on crops
- No multi-device testing (varying phone cameras, resolutions)

---

## 3. Technical Limitations

### 3.1 Inference Speed on CPU

YOLOv8n achieves real-time inference on GPU but is below real-time on CPU
(>100 ms/frame on Intel i5-class hardware). This limits:
- Direct deployment on low-cost IoT devices without GPU
- Raspberry Pi real-time detection without TFLite optimization

### 3.2 Model Interpretability

YOLOv8 is a black-box detector. We cannot explain:
- Which visual features drove a specific disease classification
- Why the model fails on particular images
- How confident the model's uncertainty is (no calibration study)

Grad-CAM or SHAP-based explanation methods would be needed for explainable AI.

### 3.3 Bounding Box Granularity

YOLOv8 outputs bounding boxes, not segmentation masks. For precision agriculture:
- Exact lesion area cannot be computed
- Disease severity (lesion area %) cannot be measured from bounding boxes
- Multiple small spots on one leaf may be missed or merged

Instance segmentation (YOLOv8-seg) would address this.

### 3.4 Hyperparameter Sensitivity

Limited hyperparameter search was performed due to computational constraints.
The reported results used standard YOLOv8 hyperparameters with fixed:
- Learning rate: 1e-3 (cosine schedule)
- Augmentation severity: moderate (level 2)
- Epochs: 100

Optimal hyperparameters may differ for other datasets or hardware.

---

## 4. Scope Limitations

| Limitation | Status | Impact |
|-----------|--------|--------|
| Single crop (tomato only) | By design | Medium |
| PlantVillage source only | Dataset constraint | High |
| No segmentation masks | Architecture choice | Medium |
| No real field validation | Resource constraint | High |
| No model explainability | Out of scope | Low |
| No multi-disease co-infection | Dataset constraint | Medium |
| CPU inference >100ms | Hardware limitation | Low |

---

## 5. Ethical Considerations

- **Over-reliance risk:** Farmers may reject correct agronomist advice in favour of
  AI predictions, even when the AI is uncertain.
- **Equity gap:** High-resolution smartphone cameras are required for best accuracy.
  Low-income smallholder farmers may use lower-quality devices.
- **Data privacy:** Camera-based field monitoring could inadvertently capture
  identifying information about farm workers or property.

---

*For planned improvements, see [FUTURE_IMPROVEMENTS.md](FUTURE_IMPROVEMENTS.md).*
