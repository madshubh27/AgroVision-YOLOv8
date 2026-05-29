# 🚀 Future Improvements

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## 1. Short-Term (< 1 Month)

### 1.1 Real Field Image Validation
**Priority: HIGH**

```python
# Collect 100–200 genuine field photographs via smartphone
# Annotate using Roboflow / LabelImg
# Evaluate trained models on this out-of-distribution dataset

python src/evaluate.py \
    --weights models/weights/yolov8n_augmented_best.pt \
    --data    configs/field_dataset.yaml \
    --split   test
```

Expected result: Confirms that augmented models generalise to real images;
provides true deployment gap measurement vs. synthetic robustness score.

### 1.2 Severity Grading Head
**Priority: MEDIUM**

Add a secondary regression head to predict lesion severity (0–1 scale)
alongside the bounding box. This requires severity-labelled annotations
(could be approximated by lesion area fraction).

### 1.3 Test-Time Augmentation (TTA)
**Priority: LOW — Easy win**

```python
# Already supported by Ultralytics
results = model.predict(source, augment=True)   # 3× inference, +2–4% mAP
```

### 1.4 Calibration Study
Measure Expected Calibration Error (ECE) to verify confidence scores
are statistically meaningful probabilities.

---

## 2. Medium-Term (1–3 Months)

### 2.1 Multi-Crop Expansion

| Crop | Disease Count | Dataset Source |
|------|-------------|---------------|
| Maize | 4 | PlantVillage |
| Rice | 3 | Rice Disease Dataset (Kaggle) |
| Wheat | 5 | Wheat Disease (GitHub) |
| Cassava | 5 | Cassava Leaf Dataset (Kaggle) |

**Implementation:**
```yaml
# configs/multi_crop_dataset.yaml
nc: 17  # tomato(10) + maize(4) + rice(3)
names: [healthy_tomato, bacterial_spot, ..., rice_blast, ...]
```

### 2.2 YOLOv8 Segmentation (Instance Masks)

```python
# Switch from detection to segmentation model
from ultralytics import YOLO
model = YOLO("yolov8n-seg.pt")   # Segmentation variant
```

Benefits:
- Exact lesion area measurement
- Disease severity grading (lesion area / total leaf area)
- More precise treatment zone identification

### 2.3 Knowledge Distillation

Train a tiny student model (< 1M parameters) from YOLOv8s teacher:

```
YOLOv8s (11M params, teacher) → Knowledge Distillation → Custom tiny model (< 1M params)

Benefit: 10× faster inference for IoT devices
Cost: 2–4% mAP reduction (acceptable for edge deployment)
```

### 2.4 Domain Adaptation with Contrastive Learning

Use few real field images (50–100) as adaptation targets:

```python
# Approach: DANN (Domain Adversarial Neural Networks)
# or SimCLR contrastive fine-tuning
# Closes the remaining synthetic → real gap
```

---

## 3. Mobile Deployment

### 3.1 Android App (TFLite)

```bash
# Step 1: Export to TFLite INT8
python -c "
from ultralytics import YOLO
model = YOLO('models/weights/yolov8n_augmented_best.pt')
model.export(format='tflite', imgsz=320, int8=True)
"

# Step 2: Integrate with Android MLKit
# See: https://developers.google.com/ml-kit/vision/object-detection
```

**Target specs:** Galaxy A-series (mid-range), 10 FPS, < 500ms latency

### 3.2 iOS App (CoreML)

```bash
python -c "
from ultralytics import YOLO
model = YOLO('models/weights/yolov8n_augmented_best.pt')
model.export(format='coreml', imgsz=320)
"
# Use Swift Vision framework for CoreML integration
```

### 3.3 Cross-Platform (Flutter + TFLite)

Single codebase for Android + iOS using Flutter + `tflite_flutter` plugin.
Estimated effort: 2–4 weeks for a basic detection app.

---

## 4. Edge AI Deployment

### 4.1 Raspberry Pi 4

```bash
# Export ONNX (for onnxruntime on Pi)
model.export(format="onnx", imgsz=320, simplify=True)

# On Raspberry Pi
pip install onnxruntime  # CPU-only version
python src/image_predict.py --model best.onnx --image leaf.jpg
```

Expected: 2–5 FPS at 320×320 (acceptable for field use with trigger capture)

### 4.2 NVIDIA Jetson Nano

```bash
# TensorRT FP16 — fastest on Jetson
model.export(format="engine", half=True, imgsz=640)
# Expected: 15–25 FPS
```

### 4.3 Google Coral (TPU)

```bash
# Export to TFLite then quantize for Edge TPU
model.export(format="tflite", imgsz=320, int8=True)
# Compile with edgetpu_compiler for TPU acceleration
```

Expected: > 30 FPS at 320×320 with USB Coral accelerator

---

## 5. Cloud Inference API

### 5.1 FastAPI REST Endpoint

```python
# api/main.py
from fastapi import FastAPI, File, UploadFile
from src.inference import PlantDiseaseDetector
import numpy as np, cv2

app = FastAPI(title="Plant Disease Detection API", version="1.0")
detector = PlantDiseaseDetector("models/weights/best.pt")

@app.post("/v1/predict")
async def predict(file: UploadFile = File(...)):
    data  = await file.read()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    result = detector.predict(image)
    return {
        "detections": [
            {"disease": d.class_name, "confidence": d.confidence,
             "box": [d.x1, d.y1, d.x2, d.y2], "info": d.info}
            for d in result.detections
        ],
        "inference_ms": result.inference_ms,
        "n_detections": result.n_detections,
    }

# Run: uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 5.2 Docker Containerisation

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0"]
```

### 5.3 AWS Lambda Serverless

```python
# handler.py — serverless inference function
import base64, json, numpy as np, cv2
from src.inference import PlantDiseaseDetector

_detector = PlantDiseaseDetector("/opt/ml/model/best.pt")   # Lambda layer

def handler(event, context):
    img_b64 = event["body"]
    arr = np.frombuffer(base64.b64decode(img_b64), np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    result = _detector.predict(image)
    return {"statusCode": 200, "body": json.dumps(result.summary)}
```

---

## 6. Research Extensions

### 6.1 Multi-Task Learning
Jointly predict:
1. Disease class (current)
2. Severity score (0–1)
3. Recommended treatment (classification)
4. Spread risk (low/medium/high)

### 6.2 Continual Learning
Allow the model to adapt to new diseases without catastrophic forgetting
using Elastic Weight Consolidation (EWC) or replay buffers.

### 6.3 Federated Learning
Train across multiple farms without sharing raw images — preserving data
privacy while improving model generalisation across regions.

### 6.4 Vision-Language Model Integration
Use a VLM (e.g., LLaVA) to provide natural language diagnosis:
*"The tomato leaf shows signs of Early Blight with 87% confidence.
Brownish concentric rings are visible. Apply copper-based fungicide."*

---

## 7. Scalability Roadmap

```
Phase 1 (Current):   10 classes, 1 crop, synthetic robustness testing
Phase 2 (3 months):  10→50 classes, 3 crops, real field validation
Phase 3 (6 months):  Mobile app (Android/iOS), edge deployment (Jetson)
Phase 4 (12 months): Cloud API, federated learning, VLM integration
Phase 5 (24 months): Commercial deployment, IoT sensor integration
```

---

*For known limitations, see [LIMITATIONS.md](LIMITATIONS.md).*  
*For the research contribution, see [RESEARCH_CONTRIBUTION.md](RESEARCH_CONTRIBUTION.md).*
