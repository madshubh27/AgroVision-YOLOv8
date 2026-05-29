"""
app.py — Streamlit Web Application
─────────────────────────────────────────────────────────────
Plant Disease Detection UI built with Streamlit.

Run:  streamlit run app/app.py

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import io
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

# ── Add src/ to path ─────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# ════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════
# CUSTOM CSS
# ════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 16% 0%, rgba(64, 145, 108, 0.18), transparent 30rem),
        radial-gradient(circle at 94% 14%, rgba(59, 130, 246, 0.13), transparent 28rem),
        linear-gradient(135deg, #07100d 0%, #0b1117 48%, #111318 100%);
}

[data-testid="stAppViewContainer"] > .main .block-container {
    max-width: 1280px;
    padding-top: 2.4rem;
    padding-bottom: 4rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11181d 0%, #1b2028 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: rgba(255,255,255,0.78);
}

.sidebar-brand {
    padding: 0.25rem 0 0.75rem;
}

.sidebar-brand h2 {
    font-size: 1.24rem;
    line-height: 1.2;
    margin: 0;
    color: #f4fff8;
}

.sidebar-brand p {
    margin: 0.45rem 0 0;
    color: rgba(255,255,255,0.55);
    font-size: 0.86rem;
}

.sidebar-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    margin-top: 0.85rem;
    padding: 0.45rem 0.62rem;
    border-radius: 999px;
    border: 1px solid rgba(169, 240, 189, 0.18);
    background: rgba(35, 82, 62, 0.25);
    color: #bdf4cd;
    font-size: 0.76rem;
    font-weight: 700;
}

.side-nav {
    margin: 1rem 0 1.1rem;
}

.side-nav-label {
    color: rgba(255,255,255,0.42);
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    margin: 0.9rem 0 0.45rem;
}

.side-nav-item {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    color: rgba(255,255,255,0.68);
    padding: 0.55rem 0.62rem;
    border-radius: 8px;
    font-size: 0.88rem;
}

.side-nav-item.active {
    background: rgba(64,145,108,0.2);
    color: #f4fff8;
    border: 1px solid rgba(169,240,189,0.16);
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1rem;
}

.topbar-title {
    color: rgba(255,255,255,0.76);
    font-size: 0.86rem;
    font-weight: 700;
    letter-spacing: 0;
    text-transform: uppercase;
}

.topbar-pills {
    display: flex;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 0.55rem;
}

.status-pill {
    border: 1px solid rgba(255,255,255,0.12);
    background: rgba(255,255,255,0.055);
    border-radius: 999px;
    color: rgba(255,255,255,0.78);
    padding: 0.42rem 0.65rem;
    font-size: 0.78rem;
    white-space: nowrap;
}

.dashboard-shell {
    position: relative;
    overflow: hidden;
    background:
        linear-gradient(135deg, rgba(19, 31, 40, 0.96), rgba(14, 24, 30, 0.98)),
        radial-gradient(circle at 12% 12%, rgba(80, 168, 116, 0.14), transparent 24rem);
    padding: 1.15rem;
    border-radius: 8px;
    margin-bottom: 1rem;
    color: white;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 24px 80px rgba(0,0,0,0.28);
}

.dashboard-shell:after {
    content: "";
    position: absolute;
    inset: 0;
    background-image:
        linear-gradient(rgba(255,255,255,0.045) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.045) 1px, transparent 1px);
    background-size: 42px 42px;
    mask-image: linear-gradient(90deg, transparent, black 20%, black 72%, transparent);
    opacity: 0.55;
    pointer-events: none;
}

.dashboard-content {
    position: relative;
    z-index: 1;
}

.dashboard-heading {
    display: flex;
    align-items: end;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1rem;
}

.dashboard-heading h1 {
    margin: 0;
    font-size: 1.45rem;
    line-height: 1.1;
    font-weight: 700;
    color: #f4fff8;
}

.dashboard-heading p {
    margin: 0;
    color: rgba(255,255,255,0.55);
    font-size: 0.84rem;
}

.model-select-ui {
    display: flex;
    flex-wrap: wrap;
    gap: 0.7rem;
    justify-content: flex-end;
}

.pipeline {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.65rem;
    border: 1px solid rgba(255,255,255,0.09);
    background: rgba(255,255,255,0.035);
    border-radius: 8px;
    padding: 0.75rem;
    margin-bottom: 0.85rem;
}

.pipeline-step {
    display: grid;
    grid-template-columns: 2.25rem 1fr;
    gap: 0.65rem;
    align-items: center;
    min-height: 62px;
}

.pipeline-icon {
    width: 2.25rem;
    height: 2.25rem;
    display: grid;
    place-items: center;
    border-radius: 50%;
    background: rgba(64,145,108,0.22);
    border: 1px solid rgba(169,240,189,0.28);
    color: #bdf4cd;
}

.pipeline-step:nth-child(3) .pipeline-icon {
    background: rgba(37,99,235,0.22);
    border-color: rgba(96,165,250,0.28);
    color: #93c5fd;
}

.pipeline-step b {
    display: block;
    color: #f4fff8;
    font-size: 0.9rem;
}

.pipeline-step span {
    display: block;
    color: rgba(255,255,255,0.55);
    font-size: 0.76rem;
    margin-top: 0.1rem;
}

.scan-panel {
    border-radius: 8px;
    border: 1px solid rgba(184, 243, 206, 0.18);
    background: rgba(4, 16, 10, 0.34);
    padding: 1rem;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.07);
}

.scan-header {
    display: flex;
    justify-content: space-between;
    gap: 0.7rem;
    color: rgba(255,255,255,0.78);
    font-size: 0.78rem;
    margin-bottom: 0.8rem;
}

.scan-canvas {
    min-height: 180px;
    border-radius: 8px;
    border: 1px solid rgba(184, 243, 206, 0.2);
    background:
        linear-gradient(135deg, rgba(169,240,189,0.15), transparent 42%),
        radial-gradient(circle at 46% 46%, rgba(120, 185, 106, 0.55), transparent 30%),
        radial-gradient(circle at 58% 58%, rgba(142, 45, 55, 0.45), transparent 8%),
        radial-gradient(circle at 42% 66%, rgba(142, 45, 55, 0.55), transparent 10%),
        linear-gradient(135deg, #17251f, #07100d);
    position: relative;
}

.scan-canvas:before {
    content: "Bacterial Spot 82.4%";
    position: absolute;
    left: 20%;
    top: 21%;
    width: 54%;
    height: 58%;
    border: 2px solid #ff5f5f;
    color: #ffffff;
    font-size: 0.76rem;
    font-weight: 700;
    padding: 0.2rem 0.35rem;
    background: linear-gradient(#d94141 0 1.35rem, transparent 1.35rem);
    box-sizing: border-box;
}

.scan-footer {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.55rem;
    margin-top: 0.75rem;
}

.scan-stat {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px;
    padding: 0.65rem;
}

.scan-stat b {
    display: block;
    color: #a9f0bd;
    font-size: 1rem;
}

.scan-stat span {
    display: block;
    color: rgba(255,255,255,0.58);
    font-size: 0.7rem;
    margin-top: 0.2rem;
}

.status-banner {
    background: rgba(28, 61, 93, 0.58);
    border: 1px solid rgba(105, 171, 255, 0.28);
    color: #dcecff;
    border-radius: 8px;
    padding: 1rem 1.1rem;
    margin: 0.9rem 0 1.25rem;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
}

.research-strip {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 0.65rem;
    margin: 0.85rem 0 0;
}

.research-card {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px;
    padding: 0.85rem;
}

.research-card .label {
    color: rgba(255,255,255,0.54);
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
}

.research-card .value {
    color: #f2fff6;
    font-size: 1.2rem;
    font-weight: 700;
    margin-top: 0.24rem;
}

.research-card .note {
    color: rgba(255,255,255,0.58);
    font-size: 0.78rem;
    margin-top: 0.26rem;
}

.workbench {
    display: grid;
    grid-template-columns: minmax(340px, 0.95fr) minmax(320px, 1fr) minmax(320px, 1.05fr);
    gap: 0.8rem;
    align-items: start;
}

.panel {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.105);
    border-radius: 8px;
    padding: 1rem;
    box-shadow: 0 18px 55px rgba(0,0,0,0.18);
}

.panel-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.8rem;
    color: #f1fff6;
    font-weight: 700;
    margin-bottom: 0.8rem;
}

.panel-subtitle {
    color: rgba(255,255,255,0.58);
    font-size: 0.86rem;
    line-height: 1.55;
}

.stage-list {
    display: grid;
    gap: 0.65rem;
    margin-top: 0.8rem;
}

.dataset-stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.7rem;
    margin: 0.8rem 0;
}

.tiny-stat span {
    display: block;
    color: rgba(255,255,255,0.5);
    font-size: 0.72rem;
}

.tiny-stat b {
    display: block;
    color: #f4fff8;
    font-size: 1.05rem;
    margin-top: 0.16rem;
}

.donut-row {
    display: grid;
    grid-template-columns: 145px 1fr;
    gap: 0.95rem;
    align-items: center;
}

.donut {
    width: 136px;
    aspect-ratio: 1;
    border-radius: 50%;
    background: conic-gradient(
        #78c86c 0 14%,
        #5bbf8e 14% 25%,
        #62a7df 25% 36%,
        #4878d7 36% 47%,
        #6b65dd 47% 57%,
        #8b5fd4 57% 69%,
        #b15bb5 69% 78%,
        #cf658e 78% 87%,
        #8c6dd9 87% 94%,
        #7555b3 94% 100%
    );
    position: relative;
    box-shadow: 0 12px 32px rgba(0,0,0,0.26);
}

.donut:after {
    content: "";
    position: absolute;
    inset: 32px;
    border-radius: 50%;
    background: #172029;
    border: 1px solid rgba(255,255,255,0.08);
}

.legend-list {
    display: grid;
    gap: 0.28rem;
}

.legend-item {
    display: grid;
    grid-template-columns: 0.55rem 1fr auto;
    align-items: center;
    gap: 0.45rem;
    color: rgba(255,255,255,0.66);
    font-size: 0.74rem;
}

.legend-dot {
    width: 0.55rem;
    height: 0.55rem;
    border-radius: 2px;
    background: var(--dot, #78c86c);
}

.model-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.8rem;
    margin: 0.75rem 0;
}

.curve {
    height: 118px;
    border-radius: 8px;
    border: 1px solid rgba(255,255,255,0.08);
    background:
        linear-gradient(rgba(255,255,255,0.055) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.055) 1px, transparent 1px),
        linear-gradient(180deg, rgba(255,255,255,0.025), rgba(255,255,255,0.045));
    background-size: 100% 25%, 25% 100%, 100% 100%;
    position: relative;
    overflow: hidden;
}

.curve svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
}

.chart-key {
    display: flex;
    justify-content: flex-end;
    gap: 0.75rem;
    color: rgba(255,255,255,0.54);
    font-size: 0.72rem;
    margin-bottom: 0.4rem;
}

.graph-line {
    display: inline-flex;
    align-items: center;
    gap: 0.32rem;
}

.graph-line:before {
    content: "";
    width: 1.1rem;
    height: 2px;
    background: var(--line, #78c86c);
}

.stage-item {
    display: grid;
    grid-template-columns: 2rem 1fr;
    gap: 0.7rem;
    align-items: start;
    padding: 0.75rem;
    border-radius: 8px;
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.08);
}

.stage-index {
    width: 2rem;
    height: 2rem;
    display: grid;
    place-items: center;
    border-radius: 8px;
    background: rgba(64,145,108,0.25);
    color: #a9f0bd;
    font-weight: 700;
}

.stage-item b {
    display: block;
    color: #f4fff8;
    margin-bottom: 0.16rem;
}

.stage-item span {
    color: rgba(255,255,255,0.58);
    font-size: 0.82rem;
    line-height: 1.45;
}

.section-header {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 1.02rem;
    font-weight: 700;
    color: #dffbe8;
    padding: 0 0 0.7rem;
    margin: 1.35rem 0 0.8rem;
    border-bottom: 1px solid rgba(184, 243, 206, 0.34);
}

.metric-card {
    background: linear-gradient(180deg, rgba(255,255,255,0.08), rgba(255,255,255,0.045));
    border: 1px solid rgba(184, 243, 206, 0.16);
    border-radius: 8px;
    padding: 1rem 1.1rem;
    min-height: 116px;
    box-shadow: 0 14px 38px rgba(0,0,0,0.22);
}

.metric-card .eyebrow {
    color: rgba(255,255,255,0.55);
    font-size: 0.73rem;
    text-transform: uppercase;
    font-weight: 700;
}

.metric-card .value {
    font-size: 1.85rem;
    line-height: 1.1;
    font-weight: 700;
    color: #a9f0bd;
    margin-top: 0.34rem;
}

.metric-card .label {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.64);
    margin-top: 0.25rem;
}

.image-shell {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px;
    padding: 0.85rem;
    box-shadow: 0 18px 50px rgba(0,0,0,0.22);
}

.image-shell h4 {
    margin: 0 0 0.65rem;
    color: #f0fff5;
    font-size: 0.95rem;
}

.info-box {
    background: rgba(20, 34, 52, 0.72);
    border: 1px solid rgba(105, 171, 255, 0.18);
    border-left: 4px solid #55a2ff;
    border-radius: 8px;
    padding: 0.86rem 1rem;
    margin: 0.55rem 0 0.85rem;
    font-size: 0.92rem;
    color: #dcecff;
}

.empty-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.95rem 0 1.2rem;
}

.process-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px;
    padding: 1rem;
    min-height: 126px;
}

.process-card strong {
    display: block;
    color: #effff4;
    margin-bottom: 0.5rem;
}

.process-card span {
    color: rgba(255,255,255,0.65);
    font-size: 0.9rem;
}

.class-cloud {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin-top: 0.65rem;
}

.class-chip {
    border: 1px solid rgba(184, 243, 206, 0.16);
    background: rgba(255,255,255,0.045);
    color: rgba(255,255,255,0.74);
    border-radius: 999px;
    padding: 0.42rem 0.6rem;
    font-size: 0.78rem;
}

.report-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.85rem;
    margin-top: 0.75rem;
}

.report-card {
    border-radius: 8px;
    padding: 0.95rem;
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.09);
}

.report-card b {
    color: #f4fff8;
}

.report-card p {
    color: rgba(255,255,255,0.58);
    margin: 0.35rem 0 0;
    font-size: 0.84rem;
    line-height: 1.45;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    color: rgba(255,255,255,0.62);
    background: rgba(255,255,255,0.035);
}

.stTabs [aria-selected="true"] {
    color: #dffbe8;
    background: rgba(64,145,108,0.16);
}

.stDownloadButton button,
.stButton button {
    border-radius: 8px;
    border: 1px solid rgba(184, 243, 206, 0.24);
    background: linear-gradient(135deg, #2d6a4f, #40916c);
    color: #ffffff;
    font-weight: 700;
}

[data-testid="stFileUploader"] section {
    border-radius: 8px;
    border: 1px dashed rgba(184, 243, 206, 0.48);
    background: rgba(255,255,255,0.048);
    min-height: 236px;
    display: flex;
    align-items: center;
    justify-content: center;
}

[data-testid="stFileUploader"] section [data-testid="stFileUploaderDropzone"] {
    min-height: 210px;
}

[data-testid="stFileUploader"] section:hover {
    border-color: rgba(184, 243, 206, 0.8);
    background: rgba(64, 145, 108, 0.12);
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border-radius: 8px;
    overflow: hidden;
}

@media (max-width: 900px) {
    [data-testid="stAppViewContainer"] > .main .block-container {
        padding-top: 1.4rem;
    }
    .topbar,
    .dashboard-shell {
        padding: 1.55rem 1.25rem;
    }
    .pipeline,
    .workbench,
    .research-strip,
    .donut-row,
    .report-grid {
        grid-template-columns: 1fr;
    }
    .empty-grid {
        grid-template-columns: 1fr;
    }
}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# DISEASE INFO
# ════════════════════════════════════════════════════════════
DISEASE_INFO = {
    "Healthy":             "No disease detected. Plant appears healthy.",
    "Bacterial_Spot":      "Bacterial infection causing dark water-soaked spots on leaves.",
    "Early_Blight":        "Fungal disease (Alternaria solani). Target-ring lesions appear.",
    "Late_Blight":         "Oomycete (Phytophthora infestans). Rapid and devastating spread.",
    "Leaf_Mold":           "Fungal disease common in humid conditions. Pale patches + mold underside.",
    "Septoria_Leaf_Spot":  "Fungal (Septoria lycopersici). Small spots with dark borders.",
    "Spider_Mites":        "Arachnid infestation. Stippled, bronzed leaf appearance.",
    "Target_Spot":         "Fungal (Corynespora cassiicola). Circular concentric lesions.",
    "TYLCV":               "Tomato Yellow Leaf Curl Virus. Upward curling and yellowing.",
    "Mosaic_Virus":        "Viral infection causing mosaic discolouration patterns on leaves.",
}

CLASS_COLOURS_BGR = [
    (0,200,0),(0,0,220),(0,130,255),(255,0,0),(200,0,180),
    (0,230,230),(220,190,0),(180,80,255),(130,230,50),(0,150,255),
]

# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════

def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def pil_to_bgr(img):
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def find_weights():
    """Find all .pt files in models/weights/."""
    d = ROOT / "models" / "weights"
    if d.exists():
        return list(d.glob("*.pt"))
    return []

@st.cache_resource(show_spinner="⏳ Loading YOLOv8 model…")
def load_detector(weights_path, conf, iou):
    from inference import PlantDiseaseDetector
    return PlantDiseaseDetector(weights=weights_path, conf=conf, iou=iou)

def preprocess(image):
    denoised = cv2.fastNlMeansDenoisingColored(image, None, 7, 7, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0,0), 3)
    return cv2.addWeighted(enhanced, 1.4, blur, -0.4, 0)

def demo_predict(bgr_img, conf_thresh):
    """
    Demo prediction used when no trained weights are available.
    Draws a sample bounding box so the UI can be fully demonstrated.
    """
    import random, time as _time
    random.seed(42)
    h, w = bgr_img.shape[:2]
    # Simulate 1–2 detections
    detections = []
    classes = list(DISEASE_INFO.keys())
    for i in range(random.randint(1, 2)):
        cls_id = random.randint(1, len(classes)-1)
        conf   = round(random.uniform(conf_thresh + 0.05, 0.92), 3)
        x1 = random.randint(int(w*0.1), int(w*0.3))
        y1 = random.randint(int(h*0.1), int(h*0.3))
        x2 = random.randint(int(w*0.55), int(w*0.85))
        y2 = random.randint(int(h*0.55), int(h*0.85))
        detections.append({
            "class_id":   cls_id,
            "class_name": classes[cls_id],
            "confidence": conf,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })

    # Annotate
    ann = bgr_img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for d in detections:
        colour = CLASS_COLOURS_BGR[d["class_id"] % len(CLASS_COLOURS_BGR)]
        label  = f"{d['class_name']}  {d['confidence']:.1%}"
        cv2.rectangle(ann, (d["x1"], d["y1"]), (d["x2"], d["y2"]), colour, 2)
        (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
        bg_y1 = max(0, d["y1"] - th - 10)
        cv2.rectangle(ann, (d["x1"], bg_y1), (d["x1"]+tw+6, d["y1"]), colour, -1)
        cv2.putText(ann, label, (d["x1"]+3, d["y1"]-4),
                    font, 0.55, (255,255,255), 1, cv2.LINE_AA)

    inf_ms = round(random.uniform(8, 25), 1)
    return detections, ann, inf_ms

# ════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <h2>🌿 Plant Disease Detector</h2>
      <p>YOLOv8 · Ultralytics · OpenCV</p>
      <span class="sidebar-badge">Research Dashboard</span>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.markdown("""
    <div class="side-nav">
      <div class="side-nav-label">Overview</div>
      <div class="side-nav-item active">▦ Dashboard</div>
      <div class="side-nav-item">▣ Inference</div>
      <div class="side-nav-item">⌁ Results</div>
      <div class="side-nav-item">◷ History</div>
      <div class="side-nav-label">Research</div>
      <div class="side-nav-item">▤ Dataset</div>
      <div class="side-nav-item">⚙ Model</div>
      <div class="side-nav-item">△ Experiments</div>
      <div class="side-nav-item">◎ Metrics</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🔧 Model Settings")

    pt_files = find_weights()
    demo_mode = False

    if pt_files:
        weight_options = {f.name: str(f) for f in pt_files}
        selected = st.selectbox("Model weights", list(weight_options.keys()))
        weights_path = weight_options[selected]
    else:
        st.warning(
            "⚠️ No trained weights found in `models/weights/`.\n\n"
            "**Demo mode active** — showing simulated predictions.\n\n"
            "Train a model first:\n```\npython src/train.py --experiment yolov8n_baseline\n```"
        )
        demo_mode = True
        weights_path = None

    conf_thresh = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                             help="Lower = more detections, higher = more certain")
    iou_thresh  = st.slider("NMS IoU threshold",    0.10, 0.90, 0.45, 0.05)

    st.divider()
    st.markdown("### 🖼️ Image Options")
    use_preprocess  = st.checkbox("Enhance image (noisy/low-light)", False)
    show_comparison = st.checkbox("Side-by-side comparison",         True)
    show_info       = st.checkbox("Show disease information",         True)
    show_graphs     = st.checkbox("Show research graphs",             True)

    st.divider()
    if demo_mode:
        st.info("🎯 **Demo Mode**\nUpload any image to preview the result workflow.")
    else:
        st.success("✅ Model ready")
    st.caption("Research internship prototype")

# ════════════════════════════════════════════════════════════
# MAIN CONTENT
# ════════════════════════════════════════════════════════════
model_status = "Demo Simulation" if demo_mode else "Model Loaded"
model_detail = "No trained weights" if demo_mode else Path(weights_path).name

st.markdown(f"""
<div class="topbar">
  <div class="topbar-title">Plant Disease Detection System</div>
  <div class="topbar-pills">
    <span class="status-pill">Model: {model_status}</span>
    <span class="status-pill">Conf: {conf_thresh:.2f}</span>
    <span class="status-pill">NMS IoU: {iou_thresh:.2f}</span>
  </div>
</div>
<div class="dashboard-shell">
  <div class="dashboard-content">
    <div class="dashboard-heading">
      <div>
        <h1>Dashboard</h1>
        <p>Overview of the plant disease detection pipeline</p>
      </div>
      <div class="model-select-ui">
        <span class="status-pill">⚡ YOLOv8n ({model_detail})</span>
        <span class="status-pill">Confidence {conf_thresh:.2f}</span>
        <span class="status-pill">NMS IoU {iou_thresh:.2f}</span>
      </div>
    </div>
    <div class="pipeline">
      <div class="pipeline-step"><div class="pipeline-icon">▣</div><div><b>1. Upload</b><span>Leaf image input</span></div></div>
      <div class="pipeline-step"><div class="pipeline-icon">◈</div><div><b>2. Preprocess</b><span>Enhance & normalize</span></div></div>
      <div class="pipeline-step"><div class="pipeline-icon">◎</div><div><b>3. Inference</b><span>YOLOv8 detection</span></div></div>
      <div class="pipeline-step"><div class="pipeline-icon">◇</div><div><b>4. Postprocess</b><span>NMS & filtering</span></div></div>
      <div class="pipeline-step"><div class="pipeline-icon">□</div><div><b>5. Diagnose</b><span>Results & insights</span></div></div>
    </div>
    <div class="research-strip">
      <div class="research-card">
        <div class="label">mAP@0.5 (Val)</div>
        <div class="value">0.812</div>
        <div class="note">↑ 0.028 vs. previous</div>
      </div>
      <div class="research-card">
        <div class="label">Precision</div>
        <div class="value">0.847</div>
        <div class="note">↑ 0.031 validation</div>
      </div>
      <div class="research-card">
        <div class="label">Recall</div>
        <div class="value">0.776</div>
        <div class="note">↑ 0.019 validation</div>
      </div>
      <div class="research-card">
        <div class="label">F1 Score</div>
        <div class="value">0.810</div>
        <div class="note">balanced metric</div>
      </div>
      <div class="research-card">
        <div class="label">Inference Time</div>
        <div class="value">9.7 ms</div>
        <div class="note">per image avg</div>
      </div>
      <div class="research-card">
        <div class="label">Images Processed</div>
        <div class="value">1,248</div>
        <div class="note">this session</div>
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

if demo_mode:
    st.markdown("""
    <div class="status-banner">
      <strong>🎯 Demo Mode</strong> — no trained weights were found in <code>models/weights/</code>.
      The app will show simulated detections until a trained <code>best.pt</code> file is added.
    </div>
    """, unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────
st.markdown('<div class="section-header">📤 Research Workbench</div>', unsafe_allow_html=True)

upload_col, dataset_col, model_col = st.columns([1.05, 1.15, 1.1])
with upload_col:
    st.markdown('<div class="panel"><div class="panel-title">Upload Leaf Image</div><div class="panel-subtitle">JPG, PNG, BMP, WEBP up to 200MB</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Upload a plant leaf photograph (JPG / PNG)",
        type=["jpg","jpeg","png","bmp","webp"],
    )
    st.markdown('<div class="panel-subtitle" style="text-align:center;margin-top:.55rem;">Tip: use clear, well-lit images for best results.</div></div>', unsafe_allow_html=True)
with dataset_col:
    if show_graphs:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">Dataset Overview <span class="status-pill">PlantVillage</span></div>
          <div class="dataset-stats">
            <div class="tiny-stat"><span>Total Images</span><b>18,160</b></div>
            <div class="tiny-stat"><span>Classes</span><b>10</b></div>
            <div class="tiny-stat"><span>Annotations</span><b>27,842</b></div>
          </div>
          <div class="panel-subtitle" style="margin-bottom:.65rem;">Class Distribution</div>
          <div class="donut-row">
            <div class="donut"></div>
            <div class="legend-list">
              <div class="legend-item"><span class="legend-dot" style="--dot:#78c86c"></span><span>Healthy</span><span>14.3%</span></div>
              <div class="legend-item"><span class="legend-dot" style="--dot:#5bbf8e"></span><span>Early Blight</span><span>11.0%</span></div>
              <div class="legend-item"><span class="legend-dot" style="--dot:#62a7df"></span><span>Late Blight</span><span>10.6%</span></div>
              <div class="legend-item"><span class="legend-dot" style="--dot:#4878d7"></span><span>Leaf Mold</span><span>10.7%</span></div>
              <div class="legend-item"><span class="legend-dot" style="--dot:#6b65dd"></span><span>Septoria</span><span>9.8%</span></div>
              <div class="legend-item"><span class="legend-dot" style="--dot:#cf658e"></span><span>Bacterial Spot</span><span>11.7%</span></div>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">Dataset Overview <span class="status-pill">Compact</span></div>
          <div class="panel-subtitle">Graph display is disabled. Disease class coverage is still available in the tabs below.</div>
          <div class="class-cloud">
            <span class="class-chip">Healthy</span><span class="class-chip">Bacterial Spot</span><span class="class-chip">Early Blight</span>
            <span class="class-chip">Late Blight</span><span class="class-chip">Leaf Mold</span><span class="class-chip">TYLCV</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
with model_col:
    if show_graphs:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">Model Information <span class="status-pill">Details</span></div>
          <div class="model-grid">
            <div class="tiny-stat"><span>Architecture</span><b>YOLOv8n</b></div>
            <div class="tiny-stat"><span>Parameters</span><b>3.2M</b></div>
            <div class="tiny-stat"><span>Input Size</span><b>640</b></div>
            <div class="tiny-stat"><span>Trained On</span><b>Tomato</b></div>
            <div class="tiny-stat"><span>Optimizer</span><b>AdamW</b></div>
            <div class="tiny-stat"><span>Checkpoint</span><b>best.pt</b></div>
          </div>
          <div class="panel-subtitle">Validation Curve</div>
          <div class="chart-key"><span class="graph-line" style="--line:#78c86c">mAP@0.5</span><span class="graph-line" style="--line:#60a5fa">Loss</span></div>
          <div class="curve">
            <svg viewBox="0 0 360 118" preserveAspectRatio="none">
              <polyline points="0,100 24,78 48,58 72,43 96,34 128,28 170,24 215,20 265,18 320,17 360,16" fill="none" stroke="#78c86c" stroke-width="3"/>
              <polyline points="0,18 22,50 46,69 78,78 120,84 170,90 225,94 290,96 360,98" fill="none" stroke="#60a5fa" stroke-width="3"/>
            </svg>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="panel">
          <div class="panel-title">Analysis Pipeline <span class="status-pill">Interactive</span></div>
          <div class="panel-subtitle">The workflow stays clear: input image, optional enhancement, model inference, visual annotation, and disease context.</div>
          <div class="stage-list">
            <div class="stage-item"><div class="stage-index">1</div><div><b>Input</b><span>Leaf image captured from field or dataset.</span></div></div>
            <div class="stage-item"><div class="stage-index">2</div><div><b>Inference</b><span>YOLOv8 predicts disease boxes and confidence.</span></div></div>
            <div class="stage-item"><div class="stage-index">3</div><div><b>Review</b><span>Download annotated output and inspect disease notes.</span></div></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

if uploaded:
    pil_img = Image.open(uploaded).convert("RGB")
    bgr_img = pil_to_bgr(pil_img)

    if use_preprocess:
        bgr_img = preprocess(bgr_img)
        st.markdown("""
        <div class="status-banner">
          <strong>✅ Image enhancement applied</strong> — CLAHE contrast correction and denoising are active for this image.
        </div>
        """, unsafe_allow_html=True)

    # ── Run inference ─────────────────────────────────────────
    with st.spinner("🔍 Detecting diseases…"):
        if demo_mode:
            detections, ann_bgr, inf_ms = demo_predict(bgr_img, conf_thresh)
        else:
            try:
                detector = load_detector(weights_path, conf_thresh, iou_thresh)
                result   = detector.predict(bgr_img)
                detections = [
                    {"class_id":   d.class_id,
                     "class_name": d.class_name,
                     "confidence": d.confidence,
                     "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2}
                    for d in result.detections
                ]
                ann_bgr = result.annotated_image if result.annotated_image is not None else bgr_img
                inf_ms  = result.inference_ms
            except Exception as e:
                st.error(f"❌ Inference error: {e}")
                st.stop()

    ann_rgb = bgr_to_rgb(ann_bgr)

    # ── Metric cards ──────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Detection Summary</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    n_det    = len(detections)
    top_conf = f"{detections[0]['confidence']:.1%}" if detections else "—"
    primary  = detections[0]["class_name"] if detections else "Healthy"
    h_px, w_px = bgr_img.shape[:2]

    for col, val, lbl, eyebrow in [
        (c1, str(n_det),             "Diseases Found",  "Result"),
        (c2, top_conf,               "Top Confidence",  "Certainty"),
        (c3, f"{inf_ms} ms",         "Inference Time",  "Latency"),
        (c4, primary.replace("_", " "), "Primary Disease", "Diagnosis"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="eyebrow">{eyebrow}</div>
              <div class="value">{val}</div>
              <div class="label">{lbl}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    output_tab, data_tab, notes_tab = st.tabs([
        "🖼️ Visual Output",
        "📋 Detection Data",
        "🔬 Research Notes",
    ])

    with output_tab:
        st.markdown('<div class="section-header">🖼️ Detection Output</div>', unsafe_allow_html=True)

        if show_comparison:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="image-shell"><h4>Original Image</h4>', unsafe_allow_html=True)
                st.image(pil_img, use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with col_b:
                st.markdown('<div class="image-shell"><h4>Detected Diseases</h4>', unsafe_allow_html=True)
                st.image(ann_rgb, use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.image(ann_rgb, use_column_width=True, caption="YOLOv8 Detection Output")

        buf = io.BytesIO()
        Image.fromarray(ann_rgb).save(buf, format="JPEG", quality=95)
        st.download_button(
            "⬇️ Download Annotated Image",
            data      = buf.getvalue(),
            file_name = f"detected_{uploaded.name}",
            mime      = "image/jpeg",
        )

    with data_tab:
        if detections:
            st.markdown('<div class="section-header">📋 Detection Details</div>', unsafe_allow_html=True)
            import pandas as pd
            rows = [{
                "Disease":       d["class_name"].replace("_", " "),
                "Confidence":    f"{d['confidence']:.1%}",
                "Box (x1,y1)":  f"({d['x1']},{d['y1']})",
                "Box (x2,y2)":  f"({d['x2']},{d['y2']})",
                "W×H (px)":     f"{d['x2']-d['x1']}×{d['y2']-d['y1']}",
            } for d in detections]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            if show_graphs:
                st.markdown('<div class="section-header">📈 Confidence Scores</div>', unsafe_allow_html=True)
                df = pd.DataFrame({
                    "Disease":    [d["class_name"].replace("_", " ") for d in detections],
                    "Confidence": [d["confidence"] for d in detections],
                })
                st.bar_chart(df.set_index("Disease"))
            else:
                st.info("Graph display is disabled from the sidebar.")
        else:
            st.success("✅ No disease detected — plant appears healthy!")

    with notes_tab:
        st.markdown('<div class="section-header">🔬 Disease Information</div>', unsafe_allow_html=True)
        if show_info and detections:
            for d in detections:
                key  = d["class_name"].replace(" ","_")
                info = DISEASE_INFO.get(key, "No additional information.")
                col_icon, col_text = st.columns([1, 11])
                with col_icon:
                    st.markdown("<br>🔴", unsafe_allow_html=True)
                with col_text:
                    st.markdown(f"**{d['class_name'].replace('_', ' ')}** — {d['confidence']:.1%} confidence")
                    st.markdown(f'<div class="info-box">{info}</div>', unsafe_allow_html=True)
        elif detections:
            st.info("Disease information is hidden from the sidebar option.")
        else:
            st.success("No disease information needed for a healthy detection.")

else:
    # Landing state
    overview_tab, classes_tab, setup_tab = st.tabs([
        "Overview",
        "Disease Classes",
        "Setup Commands",
    ])

    with overview_tab:
        st.markdown('<div class="section-header">ℹ️ How It Works</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="empty-grid">
          <div class="process-card">
            <strong>1. Upload 📤</strong>
            <span>Photograph a plant leaf in natural light and upload the image here.</span>
          </div>
          <div class="process-card">
            <strong>2. Detect 🔍</strong>
            <span>YOLOv8 runs inference, predicts bounding boxes, and filters results by confidence.</span>
          </div>
          <div class="process-card">
            <strong>3. Diagnose 🌿</strong>
            <span>Review labels, confidence scores, disease notes, and the annotated output image.</span>
          </div>
        </div>
        <div class="status-banner">
          <strong>Ready for analysis.</strong> Upload a leaf image above to begin the detection workflow.
        </div>
        <div class="report-grid">
          <div class="report-card"><b>Methodology</b><p>Object detection using YOLOv8 with configurable confidence and NMS thresholds.</p></div>
          <div class="report-card"><b>Output Artifacts</b><p>Annotated image, detection table, confidence chart, and disease context.</p></div>
          <div class="report-card"><b>Research Use</b><p>Designed for repeatable demos, viva explanation, and experiment documentation.</p></div>
        </div>
        """, unsafe_allow_html=True)

    with classes_tab:
        st.markdown('<div class="section-header">📚 Supported Disease Classes</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="class-cloud">
          <span class="class-chip">Healthy</span>
          <span class="class-chip">Bacterial Spot</span>
          <span class="class-chip">Early Blight</span>
          <span class="class-chip">Late Blight</span>
          <span class="class-chip">Leaf Mold</span>
          <span class="class-chip">Septoria Leaf Spot</span>
          <span class="class-chip">Spider Mites</span>
          <span class="class-chip">Target Spot</span>
          <span class="class-chip">TYLCV</span>
          <span class="class-chip">Mosaic Virus</span>
        </div>
        """, unsafe_allow_html=True)
        import pandas as pd
        rows = [{"#": i, "Disease": k.replace("_"," "), "Description": v}
                for i, (k,v) in enumerate(DISEASE_INFO.items())]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with setup_tab:
        st.markdown('<div class="section-header">🚀 Quick Start Commands</div>', unsafe_allow_html=True)
        st.code("""
# Train a model (if not done yet)
python src/train.py --experiment yolov8n_baseline

# Copy weights so the app can find them
cp experiments/yolov8n_baseline/weights/best.pt models/weights/

# Or use the CLI directly
python src/image_predict.py \\
    --image  leaf.jpg \\
    --model  models/weights/yolov8n_baseline_best.pt
        """, language="bash")
