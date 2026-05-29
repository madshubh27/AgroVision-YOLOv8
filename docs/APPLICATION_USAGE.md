# 📱 Application Usage Guide

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## Starting the Application

```bash
# Navigate to project folder
cd "reserch project"

# Activate virtual environment
source venv/bin/activate

# Launch the app
streamlit run app/app.py
```

Browser opens automatically at **http://localhost:8501**

---

## UI Walkthrough

### Sidebar — Model Settings

| Control | Description | When to Adjust |
|---------|-------------|---------------|
| **Model weights** | Select `.pt` file from dropdown | Choose augmented model for field images |
| **Confidence threshold** | Slider 0.05–0.95 | Lower for early disease, higher for certainty |
| **NMS IoU threshold** | Slider 0.1–0.9 | Keep at 0.45 unless you see duplicate boxes |
| **Enhance image** | Checkbox | Enable for dark/blurry/noisy photos |
| **Side-by-side comparison** | Checkbox | See original vs detected |
| **Disease information** | Checkbox | Read disease descriptions |

### Main Area

**Step 1 — Upload**  
Click "Upload a plant leaf photograph" or drag-drop a JPG/PNG.  
Supported: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

**Step 2 — Detection runs automatically**  
The model detects disease within 1–5 seconds (depending on hardware).

**Step 3 — Review results:**
- **Metric cards** — total detections, top confidence, inference time, primary disease
- **Detection output** — annotated image with coloured boxes
- **Download** — save the annotated image
- **Detection table** — each box with class, confidence, coordinates
- **Disease information** — disease description and treatment notes
- **Confidence chart** — bar chart of all detected diseases

---

## Best Practices for Uploads

### For best detection accuracy:

✅ **Good photos:**
- Leaf fills 50–80% of frame
- Adequate lighting (not too dark or overexposed)
- In-focus, minimal motion blur
- Both sides of leaf visible when possible

❌ **Avoid:**
- Very small leaf in large background
- Extreme darkness (enable "Enhance image" instead)
- Extreme blur from motion
- Photos of dried/dead leaves (texture changed)

### For noisy / low-light images:
Enable **"Enhance image"** in the sidebar. This applies:
1. Non-local means denoising (removes grain)
2. CLAHE on L channel (boosts local contrast)
3. Unsharp mask (sharpens edges)

### For mobile camera images:
Mobile JPEG compression is handled automatically.  
If colours look wrong (HEIC from iPhone), convert to JPEG first:
```bash
# macOS: sips converts HEIC to JPEG
sips -s format jpeg photo.heic --out photo.jpg
```

---

## Interpreting Results

### Confidence Score

```
90–100%  ████████████████████  Very high certainty
70–89%   ███████████████       High certainty (reliable)
50–69%   ██████████            Moderate (review image quality)
25–49%   █████                 Low (possible but uncertain)
< 25%    Filtered out          (below confidence threshold)
```

### Bounding Box

The coloured rectangle shows **where** the disease is located on the leaf:
- Each disease class has a **unique colour**
- The label shows `<Disease Name>  <Confidence%>`
- Multiple boxes = multiple disease instances or different diseases

### No Detection Result

If the model returns 0 detections:
1. The leaf may genuinely be healthy
2. The confidence threshold may be too high — lower it to 0.10–0.15
3. The image may be too dark/blurry — enable "Enhance image"
4. The disease may not be in the model's 10-class training set

---

## Command Line Interface

For batch processing without the UI:

```bash
# Process a single image
python src/image_predict.py \
    --image  my_leaf.jpg \
    --model  models/weights/yolov8n_augmented_best.pt

# Process all images in a folder
python src/image_predict.py \
    --folder  field_photos/ \
    --model   models/weights/yolov8n_augmented_best.pt \
    --output  results/

# For dark/noisy images
python src/image_predict.py \
    --image my_leaf.jpg \
    --model best.pt \
    --preprocess \
    --conf 0.15

# Output: results/my_leaf_detected.jpg
#         results/my_leaf_comparison.jpg
#         results/predictions.csv
```

### CSV Output Format

```csv
image,n_detections,class_name,confidence,x1,y1,x2,y2,inference_ms
leaf_001.jpg,2,Early_Blight,0.8721,145,88,312,245,12.4
leaf_001.jpg,2,Bacterial_Spot,0.6432,89,200,178,290,12.4
leaf_002.jpg,0,,,,,,,8.1
```

---

## Webcam / Live Detection

```bash
# Start real-time detection (requires display)
python src/webcam_detection.py \
    --model models/weights/yolov8n_augmented_best.pt

# Keyboard controls:
#   s  = save current frame to app/outputs/
#   p  = pause/unpause
#   q  = quit

# Save as video file
python src/webcam_detection.py \
    --model best.pt --save-video

# Use IP camera
python src/webcam_detection.py \
    --model best.pt \
    --source "rtsp://192.168.1.100/stream"
```

---

## Supported Diseases

| # | Disease | Colour |
|---|---------|--------|
| 0 | Healthy | 🟢 Green |
| 1 | Bacterial Spot | 🔴 Red |
| 2 | Early Blight | 🟠 Orange |
| 3 | Late Blight | 🔵 Blue |
| 4 | Leaf Mold | 🟣 Purple |
| 5 | Septoria Leaf Spot | 🟡 Yellow |
| 6 | Spider Mites | 🔵 Cyan |
| 7 | Target Spot | 🩷 Pink |
| 8 | TYLCV | 💚 Lime |
| 9 | Mosaic Virus | 🟠 Amber |

---

## Future Extensions

### Live Camera on Mobile

Export YOLOv8 to TFLite and deploy with Android MLKit:

```python
# Export
from ultralytics import YOLO
model = YOLO("best.pt")
model.export(format="tflite", imgsz=320, int8=True)
```

```java
// Android — use Ultralytics Android SDK or TFLite Interpreter
```

### Edge Device (Raspberry Pi / Jetson)

```bash
# Export to ONNX for Raspberry Pi
python -c "from ultralytics import YOLO; YOLO('best.pt').export(format='onnx')"

# Run ONNX inference with onnxruntime on Pi
pip install onnxruntime
python src/image_predict.py --model best.onnx --image leaf.jpg
```

### Cloud Inference API

```python
# Minimal FastAPI wrapper around inference.py
from fastapi import FastAPI, File, UploadFile
from src.inference import PlantDiseaseDetector
import numpy as np, cv2

app = FastAPI()
detector = PlantDiseaseDetector("models/weights/best.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data  = await file.read()
    arr   = np.frombuffer(data, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    result = detector.predict(image)
    return {
        "detections": [
            {"class": d.class_name, "confidence": d.confidence,
             "box": [d.x1, d.y1, d.x2, d.y2]}
            for d in result.detections
        ],
        "inference_ms": result.inference_ms,
    }

# Run: uvicorn api:app --host 0.0.0.0 --port 8000
```

---

*For deployment setup, see [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md).*  
*For technical details, see [INFERENCE_WORKFLOW.md](INFERENCE_WORKFLOW.md).*
