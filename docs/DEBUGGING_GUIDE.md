# 🔧 Debugging Guide — "Same Prediction For Every Image"

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

> **Symptom:** YOLOv8 predicts the **same class** (e.g., always "Early Blight" or always "Healthy")
> regardless of input image.  
> **Root cause:** Almost always a **data problem**, not a model problem.

---

## ⚡ Quick Diagnosis — Run These First

```bash
cd "reserch project"
source venv/bin/activate

# Step 1: Master check (run this FIRST)
python debug/debug_dataset.py --data configs/dataset.yaml

# Step 2: Deep annotation scan
python debug/check_annotations.py --data configs/dataset.yaml --full

# Step 3: Visual check (FASTEST way to spot wrong labels)
python debug/visualize_labels.py --save --no-display

# Step 4: Class distribution chart
python debug/class_distribution.py

# Step 5: Verify YAML
python debug/verify_yaml.py --data configs/dataset.yaml

# Step 6: Sanity experiment (proves pipeline works)
python debug/sanity_check_experiment.py --epochs 5
```

---

## 🔍 The 12 Root Causes — Ranked by Likelihood

### ★ CAUSE 1 — All Labels Are Class 0 (Most Common)

**Symptom:** Model always predicts the same disease.  
**Why:** If your label conversion script had an off-by-one error, every image
gets class 0, so the model only learns to detect class 0.

**Diagnosis:**
```bash
python debug/check_annotations.py --data configs/dataset.yaml --full
```

**Fix:**
```python
# WRONG: using 1-indexed class IDs
label = f"{class_id} {xc} {yc} {w} {h}"   # class_id starts at 1

# CORRECT: YOLO uses 0-indexed class IDs
label = f"{class_id - 1} {xc} {yc} {w} {h}"
```

**Check your label files:**
```bash
head -5 datasets/train/labels/img001.txt
# Should show: 0 0.512 0.488 0.234 0.198
# NOT:         1 0.512 0.488 0.234 0.198  (wrong if nc=10 and class 0 = Healthy)
```

---

### ★ CAUSE 2 — Wrong Class Mapping in dataset.yaml

**Symptom:** Model detects something, but always calls it "Healthy" or always the same disease.  
**Why:** The `names` list in `dataset.yaml` doesn't match the integer class IDs in your `.txt` files.

**Diagnosis:**
```bash
python debug/verify_yaml.py
```

**Fix — dataset.yaml must match your annotation classes exactly:**
```yaml
nc: 10
names:
  - Healthy           # class 0 in all .txt files
  - Bacterial_Spot    # class 1
  - Early_Blight      # class 2
  - Late_Blight       # class 3
  - Leaf_Mold         # class 4
  - Septoria_Leaf_Spot # class 5
  - Spider_Mites      # class 6
  - Target_Spot       # class 7
  - TYLCV             # class 8
  - Mosaic_Virus      # class 9
```

---

### ★ CAUSE 3 — Dataset Has Only 1 Class Annotated

**Symptom:** All annotations in every .txt file are class 0.  
**Why:** Often from PlantVillage which provides image-level labels — converting
folder names to class IDs can fail if the folder→class_id mapping is wrong.

**PlantVillage Correct Mapping:**
```python
# When converting PlantVillage to YOLO format
CLASS_MAP = {
    "Tomato_healthy":              0,
    "Tomato_Bacterial_spot":       1,
    "Tomato_Early_blight":         2,
    "Tomato_Late_blight":          3,
    "Tomato_Leaf_Mold":            4,
    "Tomato_Septoria_leaf_spot":   5,
    "Tomato___Spider_mites":       6,
    "Tomato_Target_Spot":          7,
    "Tomato_Tomato_Yellow_Leaf_Curl_Virus": 8,
    "Tomato_Tomato_mosaic_virus":  9,
}
```

**Quick count check:**
```bash
# Count how many unique class IDs appear in your labels
awk '{print $1}' datasets/train/labels/*.txt | sort | uniq -c | sort -rn
```

---

### ★ CAUSE 4 — Missing Label Files (Model Sees No Objects)

**Symptom:** Model predicts everything as background / returns empty detections.  
**Why:** Images without matching `.txt` files are treated as background. If most
images are unlabelled, the model learns "no objects".

**Fix:**
```bash
# Find images with no label file
python debug/debug_dataset.py --data configs/dataset.yaml
# Look for: "N images have NO label file"

# Or manually:
for img in datasets/train/images/*.jpg; do
    stem="${img%.jpg}"
    stem="${stem##*/}"
    lbl="datasets/train/labels/${stem}.txt"
    [ -f "$lbl" ] || echo "MISSING: $lbl"
done
```

---

### ★ CAUSE 5 — Wrong Bounding Box Format

**YOLO format is normalised (values 0–1):**
```
<class_id> <x_center> <y_center> <width> <height>

Example: 3 0.512 0.488 0.234 0.198
```

**Common mistakes:**

| Mistake | Wrong | Correct |
|---------|-------|---------|
| Pixel coordinates | `3 156 200 87 64` | `3 0.512 0.488 0.234 0.198` |
| x1y1x2y2 instead of xywh | `3 0.1 0.2 0.5 0.6` (corners) | `3 0.3 0.4 0.4 0.4` (center+size) |
| Values > 1 | `3 156.2 200.4 87.3 64.1` | Normalise by image W,H |

**Fix — convert pixel bbox to YOLO:**
```python
def to_yolo(x1, y1, x2, y2, img_w, img_h):
    xc = ((x1 + x2) / 2) / img_w
    yc = ((y1 + y2) / 2) / img_h
    w  = (x2 - x1) / img_w
    h  = (y2 - y1) / img_h
    return xc, yc, w, h
```

---

### ★ CAUSE 6 — Class Imbalance (90%+ One Class)

**Symptom:** Model always predicts the majority class.  
**Fix — add class weights to training:**
```python
# In src/train.py or directly:
model.train(
    data = "configs/dataset.yaml",
    ...
    # Automatically handled by Ultralytics with:
    cls  = 0.5,   # cls loss weight
)
```

**Or oversample rare classes:**
```bash
python src/augment.py --class-ids 5 6 9 --copies 3  # Augment rare classes more
```

---

### ★ CAUSE 7 — Undertraining (Too Few Epochs)

**Symptom:** Loss still decreasing when training stops. mAP < 0.4.  
**Fix:**
```python
# In src/train.py — increase epochs
model.train(
    epochs   = 100,    # NOT 10 or 20
    patience = 30,     # Early stop after 30 epochs of no improvement
    imgsz    = 640,    # Larger is better (not 320)
    batch    = 16,     # Larger batch = more stable gradients
)
```

---

### ★ CAUSE 8 — Wrong Model Loaded at Inference

**Symptom:** Detection works during training eval but not in app.  
**Why:** The app loads `yolov8n.pt` (generic COCO model) instead of your trained weights.

**Diagnosis:**
```python
from ultralytics import YOLO
model = YOLO("models/weights/yolov8n_augmented_best.pt")
print(model.names)   # Should show your 10 disease class names, NOT COCO 80 classes
```

**Fix in app/app.py:**
```python
# Wrong:
model = YOLO("yolov8n.pt")             # Base COCO model!

# Correct:
model = YOLO("models/weights/yolov8n_augmented_best.pt")  # Your trained model
```

---

### ★ CAUSE 9 — nc Mismatch Between YAML and Weights

**Symptom:** RuntimeError or silent wrong predictions.  
**Why:** Model trained with nc=10 but yaml says nc=1 (or vice versa).

**Fix:**
```bash
python -c "
from ultralytics import YOLO
model = YOLO('models/weights/yolov8n_augmented_best.pt')
print('Model nc:', model.model.nc)
print('Model names:', model.names)
"
```

---

### ★ CAUSE 10 — Confidence Threshold Too High / Too Low

**Symptom:** All predictions filtered out, or random predictions dominate.  
**Fix — tune confidence:**
```python
results = model.predict(source, conf=0.15)  # Lower for field images
results = model.predict(source, conf=0.50)  # Higher for cleaner results
```

---

### ★ CAUSE 11 — Over-Aggressive Augmentation

**Symptom:** Model converges slowly, val loss oscillates.  
**Why:** Extreme augmentation makes every image unrecognisable.

**Fix — moderate augmentation levels:**
```python
model.train(
    ...
    degrees  = 10,     # NOT 45
    scale    = 0.3,    # NOT 0.9
    fliplr   = 0.5,
    mosaic   = 0.5,    # NOT 1.0 (disables mosaic 50% of time)
    mixup    = 0.0,    # Disable if using noisy data
)
```

---

### ★ CAUSE 12 — Using Wrong Pretrained Model Format

**Symptom:** Training starts but converges to wrong output.  
**Fix — always use official .pt files:**
```bash
# Wrong: random init
model = YOLO("yolov8n.yaml")       # No pretrained weights!

# Correct: pretrained on COCO
model = YOLO("yolov8n.pt")         # Then fine-tune on your data
```

---

## 🧰 Debugging Toolkit — All Commands

```bash
# ── Dataset checks ─────────────────────────────────────────
python debug/debug_dataset.py          # Master check
python debug/check_annotations.py --full   # Every label file
python debug/class_distribution.py    # Chart + imbalance report
python debug/visualize_labels.py --save --no-display   # See boxes
python debug/verify_yaml.py           # YAML validity

# ── Sanity experiment ───────────────────────────────────────
python debug/sanity_check_experiment.py --epochs 5   # Synthetic
python debug/sanity_check_experiment.py --from-existing --epochs 5  # Real subset

# ── Manual quick checks ─────────────────────────────────────
# How many unique classes in labels?
awk '{print $1}' datasets/train/labels/*.txt | sort | uniq -c

# Show first line of 5 random label files
ls datasets/train/labels/*.txt | shuf -n 5 | xargs head -1

# Count label files vs image files
ls datasets/train/images/*.jpg | wc -l
ls datasets/train/labels/*.txt | wc -l

# Empty label files
find datasets/ -name "*.txt" -empty | wc -l
```

---

## 📋 Fix Priority Checklist

Run in this order — stop at the first issue found:

- [ ] `python debug/verify_yaml.py` → Fix YAML first
- [ ] `awk '{print $1}' datasets/train/labels/*.txt | sort | uniq -c` → Only 1 unique class = label bug
- [ ] `python debug/debug_dataset.py` → Fix all FAIL items
- [ ] `python debug/visualize_labels.py --save --no-display` → Open `debug/label_visualization_train.jpg`
- [ ] `python debug/sanity_check_experiment.py` → Confirm pipeline works
- [ ] Retrain with fixed data + `epochs=100`
- [ ] Verify inference loads **your** weights, not base `yolov8n.pt`

---

*See also: [DATASET_VALIDATION.md](DATASET_VALIDATION.md) | [TRAINING_FIXES.md](TRAINING_FIXES.md)*
