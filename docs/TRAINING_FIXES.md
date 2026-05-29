# 🏋️ Training Fixes Guide

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## Recommended Training Configuration

```python
# src/train.py — Proven configuration for 10-class plant disease
model.train(
    data       = "configs/dataset.yaml",
    model      = "yolov8s.pt",       # Use 's' not 'n' for 10 classes
    epochs     = 100,
    imgsz      = 640,                # Full resolution
    batch      = 16,                 # 8 if GPU <6GB
    workers    = 4,
    optimizer  = "AdamW",
    lr0        = 0.001,
    lrf        = 0.01,               # Final LR = lr0 * lrf
    momentum   = 0.937,
    weight_decay = 0.0005,
    warmup_epochs = 3,
    patience   = 30,                 # Early stop
    pretrained = True,               # CRITICAL: use COCO weights
    augment    = True,
    degrees    = 10,                 # Gentle rotation
    scale      = 0.3,
    fliplr     = 0.5,
    mosaic     = 0.5,
    mixup      = 0.0,
    hsv_h      = 0.015,
    hsv_s      = 0.7,
    hsv_v      = 0.4,
)
```

---

## Problem → Fix Table

| Problem | Symptom | Fix |
|---------|---------|-----|
| Same prediction every image | mAP ≈ 0, one class only | Fix annotations → re-train |
| Loss = 0 from epoch 1 | No learning | Check labels exist and are non-empty |
| mAP = 0 on val, high on train | Overfitting | More data + augmentation + dropout |
| mAP flat after 20 epochs | Underfitting | More epochs, larger model (yolov8s→m) |
| NaN loss | Exploding gradients | Lower lr0 to 0.0001, smaller batch |
| Very slow convergence | Wrong optimizer | Use AdamW, not SGD |
| GPU out of memory | CUDA OOM | Reduce batch size or imgsz=416 |
| Model detects wrong class | Wrong class mapping | Fix dataset.yaml names order |

---

## Model Size Selection

| Model | Params | mAP (COCO) | Speed GPU | Use When |
|-------|--------|-----------|-----------|---------|
| yolov8n | 3.2M | 37.3 | 80+ FPS | Very fast, 2–3 classes |
| **yolov8s** | **11.2M** | **44.9** | **60+ FPS** | **Recommended: 5–15 classes** |
| yolov8m | 25.9M | 50.2 | 40+ FPS | 15+ classes, complex scenes |
| yolov8l | 43.7M | 52.9 | 25+ FPS | Production, large dataset |

**For 10 plant disease classes → use YOLOv8s**

```bash
python src/train.py --experiment yolov8s_augmented
```

---

## Fixing "Same Prediction" — Training After Data Fix

Once annotations are fixed, retrain with these settings:

```bash
# 1. Clean old experiment
rm -rf experiments/yolov8s_fixed/

# 2. Retrain from scratch with correct data
python src/train.py \
    --experiment yolov8s_fixed \
    --model      yolov8s.pt \
    --epochs     100 \
    --imgsz      640 \
    --batch      16
```

---

## Verify Training Is Working

After 10 epochs, check these signs of healthy training:

```
✅ Good training signs:
   - box_loss decreasing (epoch 1: ~5.0, epoch 10: ~2.0)
   - cls_loss decreasing (epoch 1: ~3.0, epoch 10: ~1.0)
   - mAP50 increasing (epoch 10: > 0.05, epoch 30: > 0.3)
   - val metrics close to train metrics (no big gap = no overfitting)

❌ Bad training signs:
   - loss = 0 from epoch 1 (no labels found)
   - mAP50 = 0.000 for all epochs (wrong nc or wrong labels)
   - val mAP50 flat, train mAP50 rising (overfitting)
   - NaN loss (learning rate too high)
```

---

## Transfer Learning — Why It Matters

```
Pre-trained on COCO (80 classes):
  ↓ Learns: edges, textures, shapes, object boundaries
  
Fine-tuned on PlantVillage (10 classes):
  ↓ Specialises: disease spots, leaf patterns, colour signatures

Result: Needs MUCH less data and fewer epochs than training from scratch.
```

**Always use:**
```python
model = YOLO("yolov8s.pt")   # ← pre-trained COCO weights
# NOT:
model = YOLO("yolov8s.yaml") # ← random init (no transfer learning)
```

---

## imgsz Matters

| imgsz | Small spot detection | Speed | Memory |
|-------|---------------------|-------|--------|
| 320   | Poor (early-stage lesions missed) | Very fast | Low |
| 416   | Moderate | Fast | Low |
| **640** | **Good** | **Moderate** | **Medium** |
| 1280  | Excellent | Slow | High |

**Plant disease: use imgsz=640**  
Small lesions on leaves need higher resolution to be detectable.

---

## Overfitting Fixes

```python
model.train(
    ...
    dropout    = 0.1,       # Add dropout to classifier head
    weight_decay = 0.001,   # Stronger L2 regularisation
    mosaic     = 1.0,       # More aggressive mosaic augmentation
    mixup      = 0.1,       # Mix two images (reduces overfit)
    copy_paste = 0.1,       # Copy-paste augmentation
    patience   = 20,        # Early stop sooner
)
```

---

## Underfitting Fixes

```python
# 1. More epochs
model.train(epochs=200)

# 2. Larger model
model = YOLO("yolov8m.pt")

# 3. Higher resolution
model.train(imgsz=1280)

# 4. Lower learning rate (slower but deeper learning)
model.train(lr0=0.0005, lrf=0.001)

# 5. More data (augment aggressively)
python src/augment.py --copies 8
```

---

## Inference Configuration for Best Results

```python
from ultralytics import YOLO

model = YOLO("models/weights/yolov8s_augmented_best.pt")

# For field images (noisy/dark) — lower threshold
results = model.predict(
    source  = "leaf.jpg",
    conf    = 0.15,          # Lower = more detections
    iou     = 0.45,          # Standard NMS threshold
    imgsz   = 640,           # Match training imgsz
    augment = True,          # Test-time augmentation (+2-4% mAP)
    verbose = False,
)

# For clean images — higher threshold
results = model.predict(source="leaf.jpg", conf=0.35)
```

---

## Full Debugging → Fix → Retrain Workflow

```bash
# Step 1: Find the bug
python debug/debug_dataset.py

# Step 2: Fix the bug (edit label conversion script)
# ...

# Step 3: Verify fix
python debug/check_annotations.py --full
python debug/visualize_labels.py --save --no-display

# Step 4: Sanity experiment with fixed data
python debug/sanity_check_experiment.py --from-existing --epochs 10

# Step 5: Full retrain
python src/train.py --experiment yolov8s_fixed --epochs 100

# Step 6: Evaluate
python src/evaluate.py --experiment yolov8s_fixed

# Step 7: Predict and verify
python src/image_predict.py \
    --model  experiments/yolov8s_fixed/weights/best.pt \
    --image  test_leaf.jpg
```
