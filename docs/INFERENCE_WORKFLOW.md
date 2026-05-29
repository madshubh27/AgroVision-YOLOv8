# 🔍 Inference Workflow

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## How YOLOv8 Inference Works (Step by Step)

Understanding the inference pipeline helps you tune thresholds and debug
detection issues.

---

### Step 1 — Image Loading & Preprocessing

```
Input: any image (file path, numpy array, PIL Image, URL)
         │
         ▼
Letterbox Resize to 640×640
(pads with grey to preserve aspect ratio — no stretching)
         │
         ▼
Normalize pixel values: [0,255] → [0.0, 1.0]
         │
         ▼
Convert to CHW tensor: (H,W,C) → (C,H,W)
         │
         ▼
Add batch dimension: (C,H,W) → (1,C,H,W)
         │
         ▼
Move to GPU/CPU memory
```

**Why letterboxing?**  
Squeezing an image distorts leaf shapes, harming aspect-ratio-sensitive disease
markers. Letterboxing adds grey borders, maintaining the exact leaf geometry.

---

### Step 2 — Backbone (Feature Extraction)

```
Input Tensor (1, 3, 640, 640)
         │
         ▼
CSPNet Backbone — DarkNet-based
  Conv layers with decreasing spatial resolution:
  640→320→160→80→40→20
         │
         ▼
P3 features  (80×80)  — small objects  (early-stage spots)
P4 features  (40×40)  — medium objects (typical lesions)
P5 features  (20×20)  — large objects  (whole-leaf blight)
```

**Multi-scale detection matters for plant disease because:**
- Early blight spots can be < 5% of leaf area → needs P3 features
- Full leaf infections can be 80% of leaf area → needs P5 features

---

### Step 3 — Neck (Feature Pyramid)

```
P3 + P4 + P5 features
         │
         ▼
PANet (Path Aggregation Network)
  Top-down: P5 → P4 → P3  (context from large to small)
  Bottom-up: P3 → P4 → P5  (detail from small to large)
         │
         ▼
Fused multi-scale feature maps
```

This ensures every scale has both **fine detail** (from small feature maps)
and **contextual understanding** (from large feature maps).

---

### Step 4 — Decoupled Head (Prediction)

YOLOv8 uses a **decoupled head** — two separate branches:

```
Fused Feature Maps
       │
       ├─── Classification Branch
       │         Predicts: Which disease class?
       │         Output: [N_classes] probability vector per cell
       │
       └─── Regression Branch
                 Predicts: Where exactly is the lesion?
                 Output: [x, y, w, h] per cell
                 (anchor-free: direct coordinate prediction)
```

**Why decouple?**  
Classification requires semantic features (what colour/texture pattern?).  
Regression requires spatial precision (exactly where is the edge?).  
Combining them into one branch forces a conflict — decoupling improves both.

---

### Step 5 — Bounding Box Decoding

Raw head outputs are in grid-relative coordinates. Decoding converts them
to pixel coordinates on the original image.

```python
# Grid cell (i, j) at stride 32 on a 640×640 image
# Head predicts: (dx, dy, dw, dh) — offsets from grid cell center

# Decode to image coordinates:
x_center = (j + sigmoid(dx)) * stride    # pixel x-center
y_center = (i + sigmoid(dy)) * stride    # pixel y-center
width    = exp(dw) * anchor_w            # pixel width
height   = exp(dh) * anchor_h           # pixel height

# Convert to (x1, y1, x2, y2):
x1 = x_center - width  / 2
y1 = y_center - height / 2
x2 = x_center + width  / 2
y2 = y_center + height / 2
```

Finally, coordinates are **rescaled** from 640×640 back to the original
image dimensions.

---

### Step 6 — Non-Maximum Suppression (NMS)

Multiple grid cells often predict boxes for the same lesion.
NMS filters these to keep only the best box per disease instance.

```
All decoded boxes (may be hundreds)
         │
         ▼
Step 1: Filter boxes with confidence < threshold (default 0.25)
         │
         ▼
Step 2: For each class separately:
   Sort remaining boxes by confidence (highest first)
   For each box B:
     If confidence > threshold: keep B
     Suppress all boxes that overlap B with IoU > 0.45
         │
         ▼
Final boxes: typically 1–5 per image in plant disease context
```

---

### Step 7 — Output

```python
# Each detection:
Detection(
    class_id   = 2,                    # 0-indexed class
    class_name = "Early_Blight",
    confidence = 0.872,                # 87.2% certain
    x1=145, y1=88, x2=312, y2=245,   # pixel bounding box
)
```

---

## Confidence Threshold — Effect on Predictions

The confidence threshold is the most important tuning parameter.

```
Confidence = P(object exists) × P(class | object)
```

| Threshold | Behaviour | Use Case |
|-----------|-----------|----------|
| 0.70+ | Very strict — only high-certainty detections | Low false-alarm environments |
| 0.40–0.60 | Balanced | General use, research benchmarking |
| **0.25** | **Default** | **Standard plant disease detection** |
| 0.10–0.20 | Sensitive — catches faint early disease | Early warning systems |
| < 0.10 | Very noisy — many false positives | Not recommended |

**Research context:**  
For agricultural disease detection, **recall matters more than precision**.
A missed disease spreads. A false alarm wastes pesticide.  
Recommended field threshold: **0.15–0.20** for early disease stages.

---

## IoU Threshold — Effect on Multiple Detections

NMS IoU controls when two overlapping boxes are merged.

```
IoU = Area(box_A ∩ box_B) / Area(box_A ∪ box_B)

If IoU(boxA, boxB) > iou_threshold:
    → Suppress the lower-confidence box
```

| IoU Threshold | Effect |
|---------------|--------|
| 0.3 | Aggressive merging — merges nearby lesions into one box |
| **0.45** | **Default — balanced** |
| 0.7 | Conservative — keeps more overlapping boxes |
| 0.9 | Almost no merging — many overlapping boxes |

**For plant disease:** Use 0.45 (default). Multiple overlapping lesions on the
same leaf are usually the same disease instance.

---

## Inference Engine Architecture

```
PlantDiseaseDetector (inference.py)
    │
    ├── __init__()         Load config: conf, iou, device
    ├── _load_model()      Lazy-load YOLO weights (once, then cached)
    ├── _auto_device()     Auto-select GPU/CPU/MPS
    │
    ├── predict(source)    Full inference pipeline
    │     ├── Load image (path / array / PIL)
    │     ├── model.predict() — YOLOv8 forward pass + NMS
    │     ├── Parse boxes → List[Detection]
    │     └── annotate_image() — draw boxes
    │
    ├── annotate_image()   Draw coloured boxes + labels on BGR image
    └── side_by_side()     Create comparison panel
```

### Code walkthrough

```python
from src.inference import PlantDiseaseDetector

# 1. Instantiate (lazy — model not loaded yet)
detector = PlantDiseaseDetector(
    weights = "models/weights/yolov8n_augmented_best.pt",
    conf    = 0.25,    # confidence threshold
    iou     = 0.45,    # NMS IoU threshold
    device  = "",      # '' = auto select
)

# 2. Predict (model loads here on first call)
result = detector.predict("leaf.jpg")

# 3. Access results
print(result.n_detections)          # e.g. 2
print(result.inference_ms)          # e.g. 12.4 ms

for d in result.detections:
    print(d.class_name, d.confidence)  # Early_Blight 0.8721
    print(d.x1, d.y1, d.x2, d.y2)    # bounding box pixels

# 4. Save annotated image
import cv2
cv2.imwrite("output.jpg", result.annotated_image)

# 5. Side-by-side comparison
import cv2
original  = cv2.imread("leaf.jpg")
comparison = detector.side_by_side(original, result.annotated_image)
cv2.imwrite("comparison.jpg", comparison)
```

---

## Device Compatibility

| Device | Config | Notes |
|--------|--------|-------|
| NVIDIA GPU | `device="0"` | Fastest; requires CUDA |
| Apple Silicon | `device="mps"` | Fast on M1/M2/M3 Macs |
| CPU | `device="cpu"` | Slowest but universally compatible |
| Auto | `device=""` | Recommended — picks best available |

```python
# Force specific device
detector = PlantDiseaseDetector(weights="best.pt", device="cpu")
```

---

## Error Handling

The inference engine handles these gracefully:

| Error | Handling |
|-------|---------|
| Image file not found | `FileNotFoundError` with clear message |
| Corrupted image | Logged warning, skipped in batch mode |
| CUDA OOM | Falls back to CPU with warning |
| No detections | Returns empty `detections=[]`, not an error |
| Wrong imgsz | YOLO auto-adjusts to valid size |

---

*For the full training pipeline, see [TRAINING_GUIDE.md](TRAINING_GUIDE.md).*  
*For deployment setup, see [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md).*
