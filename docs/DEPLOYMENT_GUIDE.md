# 🚀 Deployment Guide

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## Quick Start (3 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy your trained weights
cp experiments/yolov8n_augmented/weights/best.pt models/weights/yolov8n_augmented_best.pt

# 3. Launch the Streamlit app
streamlit run app/app.py
```

Open your browser at **http://localhost:8501**

---

## Folder Structure

```
plant-disease-yolov8/
├── app/
│   ├── app.py              ← Streamlit web application
│   ├── uploads/            ← Temp uploaded images
│   ├── outputs/            ← Annotated output images
│   ├── static/             ← CSS / JS assets
│   └── templates/          ← HTML templates (Flask alt)
├── src/
│   ├── inference.py        ← Core detection engine (import this)
│   ├── image_predict.py    ← CLI batch prediction
│   └── webcam_detection.py ← Real-time camera detection
├── models/
│   └── weights/            ← Place .pt files here
└── docs/
    ├── DEPLOYMENT_GUIDE.md     ← This file
    ├── INFERENCE_WORKFLOW.md
    └── APPLICATION_USAGE.md
```

---

## Local Deployment

### Prerequisites

| Requirement | Version | Check |
|-------------|---------|-------|
| Python | 3.9–3.11 | `python --version` |
| pip | latest | `pip --version` |
| CUDA (optional) | 11.8+ | `nvidia-smi` |

### Installation

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate.bat       # Windows

# Install all dependencies
pip install -r requirements.txt
```

### Key dependencies

```
ultralytics>=8.0.0   # YOLOv8 framework
streamlit>=1.28.0    # Web UI
opencv-python        # Image processing
torch>=2.0.0         # Deep learning backend
```

---

## Running the Application

### Option 1 — Streamlit Web App (recommended)

```bash
streamlit run app/app.py
```

Flags:
```bash
# Custom port
streamlit run app/app.py --server.port 8080

# Allow network access (LAN demo)
streamlit run app/app.py --server.address 0.0.0.0

# Disable CORS for embedded use
streamlit run app/app.py --server.enableCORS false
```

### Option 2 — CLI Prediction (single image or folder)

```bash
# Single image
python src/image_predict.py \
    --image  path/to/leaf.jpg \
    --model  models/weights/yolov8n_augmented_best.pt \
    --output app/outputs/

# Entire test folder
python src/image_predict.py \
    --folder datasets/test/images \
    --model  models/weights/yolov8n_augmented_best.pt \
    --output app/outputs/

# For noisy / low-light images
python src/image_predict.py \
    --image leaf_dark.jpg --model best.pt --preprocess
```

### Option 3 — Real-time Webcam

```bash
python src/webcam_detection.py \
    --model models/weights/yolov8n_augmented_best.pt \
    --source 0      # 0 = default camera
```

Controls: `s` = save frame, `p` = pause, `q` = quit

---

## Google Colab Deployment

```python
# Cell 1 — Mount and setup
from google.colab import drive
drive.mount('/content/drive')
%cd /content/drive/MyDrive/plant-disease-yolov8

# Cell 2 — Install
!pip install -r requirements.txt -q

# Cell 3 — Install Streamlit tunnel
!pip install streamlit pyngrok -q

# Cell 4 — Run Streamlit with public URL
import subprocess, threading
from pyngrok import ngrok

def run_streamlit():
    subprocess.run(["streamlit", "run", "app/app.py",
                    "--server.port", "8501",
                    "--server.headless", "true"])

t = threading.Thread(target=run_streamlit)
t.start()

# Get public URL
public_url = ngrok.connect(8501)
print(f"🌿 Open app: {public_url}")
```

### Colab — CLI prediction only

```python
# No tunnel needed — just run predictions and display results
!python src/image_predict.py \
    --image /content/test_leaf.jpg \
    --model models/weights/yolov8n_augmented_best.pt

# Display in notebook
import cv2
from IPython.display import display
from PIL import Image
img = Image.open("app/outputs/test_leaf_detected.jpg")
display(img)
```

---

## Production Deployment

### Docker (recommended for servers)

```dockerfile
# Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", \
     "--server.address", "0.0.0.0", \
     "--server.port", "8501"]
```

```bash
docker build -t plant-disease-app .
docker run -p 8501:8501 -v $(pwd)/models:/app/models plant-disease-app
```

### Environment Variables

```bash
# Set project root (optional — auto-detected)
export PROJECT_ROOT=/path/to/project

# Force CPU inference
export CUDA_VISIBLE_DEVICES=""

# Set default weights
export DEFAULT_WEIGHTS=/path/to/best.pt
```

---

## Model Weight Placement

After training, copy weights to the central store:

```bash
# From experiment outputs
cp experiments/yolov8n_augmented/weights/best.pt \
   models/weights/yolov8n_augmented_best.pt

cp experiments/yolov8s_augmented/weights/best.pt \
   models/weights/yolov8s_augmented_best.pt
```

The Streamlit app auto-discovers all `.pt` files in `models/weights/`.

---

## Performance Tuning

| Scenario | Recommendation |
|----------|---------------|
| Slow CPU inference | Reduce `imgsz` to 320 in `inference.py` |
| CUDA out of memory | Reduce batch size; use `half=True` |
| High false positives | Increase `conf` threshold to 0.40–0.60 |
| Missing real diseases | Lower `conf` to 0.10–0.15 |
| App feels slow | Use `@st.cache_resource` (already applied) |

---

## Troubleshooting

| Error | Likely Cause | Fix |
|-------|-------------|-----|
| `ModuleNotFoundError: ultralytics` | Not installed | `pip install ultralytics` |
| `No module named streamlit` | Not installed | `pip install streamlit` |
| `Weights not found` | Wrong path | Check `models/weights/` folder |
| `CUDA OOM` | GPU memory full | Add `--device cpu` |
| Webcam not opening | Wrong device index | Try `--source 1` or `--source 2` |
| App crashes on upload | Corrupted image | Test with a different image |

---

*See [APPLICATION_USAGE.md](APPLICATION_USAGE.md) for UI walkthrough.*  
*See [INFERENCE_WORKFLOW.md](INFERENCE_WORKFLOW.md) for technical details.*
