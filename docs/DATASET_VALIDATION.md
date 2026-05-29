# ✅ Dataset Validation Guide

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## Required Dataset Structure

```
datasets/
├── train/
│   ├── images/    ← .jpg / .png files
│   └── labels/    ← matching .txt files (same stem name)
├── val/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

## YOLO Annotation Format

Each `.txt` file = one image's annotations.  
Each line = one bounding box:

```
<class_id> <x_center> <y_center> <width> <height>
```

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| class_id | int | 0 to nc-1 | **0-indexed** class number |
| x_center | float | 0.0–1.0 | Box centre X / image width |
| y_center | float | 0.0–1.0 | Box centre Y / image height |
| width | float | 0.0–1.0 | Box width / image width |
| height | float | 0.0–1.0 | Box height / image height |

### ✅ Valid label file
```
0 0.512 0.488 0.234 0.198
3 0.721 0.321 0.154 0.203
```

### ❌ Invalid label files

```
# Wrong: 1-indexed class ID
1 0.512 0.488 0.234 0.198    ← Should be 0

# Wrong: pixel coordinates (not normalised)
3 156 200 87 64              ← Divide by image W, H

# Wrong: x1y1x2y2 format (corners not center+size)
3 0.1 0.2 0.5 0.6            ← Convert: xc=(0.1+0.5)/2=0.3, w=0.5-0.1=0.4

# Wrong: values > 1
3 156.2 200.4 87.3 64.1      ← These are pixel values, not normalised
```

---

## Validation Commands

### Full Automated Check
```bash
python debug/debug_dataset.py --data configs/dataset.yaml
```

### Check Specific Split
```bash
python debug/debug_dataset.py --data configs/dataset.yaml --split train
```

### Inspect Single Label File
```bash
python debug/check_annotations.py --file datasets/train/labels/any_image.txt
```

### View Annotated Images Visually
```bash
python debug/visualize_labels.py --save --no-display
# Opens: debug/label_visualization_train.jpg
```

### Quick Terminal Checks
```bash
# Unique class IDs in training labels
awk '{print $1}' datasets/train/labels/*.txt | sort | uniq -c | sort -rn

# Count images vs labels
echo "Images: $(ls datasets/train/images/*.jpg 2>/dev/null | wc -l)"
echo "Labels: $(ls datasets/train/labels/*.txt 2>/dev/null | wc -l)"

# Empty label files
find datasets/ -name "*.txt" -size 0 | wc -l

# First 3 lines of a sample label
head -3 "$(ls datasets/train/labels/*.txt | head -1)"
```

---

## Expected Counts for 10-Class Dataset

| Split | Images | Labels | Boxes (min) |
|-------|--------|--------|-------------|
| train | ≥1,000 | = images | ≥1,000 |
| val   | ≥200   | = images | ≥200 |
| test  | ≥200   | = images | ≥200 |

**Minimum per class:** ≥100 training images per class (200 recommended)

---

## dataset.yaml Validation

Run:
```bash
python debug/verify_yaml.py --data configs/dataset.yaml
```

Correct format:
```yaml
path: ../datasets
train: train/images
val:   val/images
test:  test/images
nc: 10
names:
  - Healthy
  - Bacterial_Spot
  - Early_Blight
  - Late_Blight
  - Leaf_Mold
  - Septoria_Leaf_Spot
  - Spider_Mites
  - Target_Spot
  - TYLCV
  - Mosaic_Virus
```

**Common YAML errors:**

| Error | Symptom | Fix |
|-------|---------|-----|
| `nc: 1` but 10 classes | Always predicts class 0 | Set `nc: 10` |
| Wrong `names` order | Right box, wrong label | Match names to your label IDs |
| Absolute paths | Breaks on other machine | Use relative paths |
| `train == val` | 100% val accuracy = overfitting | Use different dirs |

---

## PlantVillage → YOLO Conversion Checklist

If you converted PlantVillage to YOLO format:

- [ ] Each image has a matching `.txt` file (same filename, different extension)
- [ ] Background/healthy images have EMPTY `.txt` files (not missing files)
- [ ] Class IDs start from 0 (not 1)
- [ ] Folder names map correctly to class IDs:

```python
PLANTVILLAGE_CLASS_MAP = {
    "Tomato_healthy":                           0,
    "Tomato___Bacterial_spot":                  1,
    "Tomato___Early_blight":                    2,
    "Tomato___Late_blight":                     3,
    "Tomato___Leaf_Mold":                       4,
    "Tomato___Septoria_leaf_spot":              5,
    "Tomato___Spider_mites Two-spotted_spider_mite": 6,
    "Tomato___Target_Spot":                     7,
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":   8,
    "Tomato___Tomato_mosaic_virus":             9,
}
```

---

## Automated Validation Output

`debug/debug_dataset.py` creates:
- `debug/dataset_debug_report.txt` — full text report
- `debug/class_distribution.csv` — per-class counts per split

`debug/class_distribution.py` creates:
- `debug/class_distribution.png` — bar chart + pie chart (300 DPI)

`debug/visualize_labels.py` creates:
- `debug/label_visualization_train.jpg` — grid of annotated images
