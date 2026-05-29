"""
inference.py
─────────────────────────────────────────────────────────────
Core inference engine for plant disease detection.

This is the single source of truth for all prediction logic.
Every interface (Streamlit, CLI, webcam, API) calls this module.

How YOLO inference works
────────────────────────
1. IMAGE PREPROCESSING
   The input image is resized to 640×640 using letterboxing (padding
   to preserve aspect ratio), then normalized to [0, 1] float tensors.

2. FORWARD PASS
   The tensor passes through the YOLOv8 backbone (feature extraction),
   neck (multi-scale feature fusion via PANet), and the decoupled head
   which outputs:
     - Class probabilities (softmax over N classes)
     - Bounding box regressions (dx, dy, dw, dh offsets from anchors)
     - Objectness/confidence score

3. BOUNDING BOX DECODING
   YOLOv8 uses anchor-free detection. The head predicts (x, y, w, h)
   in normalized coordinates [0,1] relative to the grid cell.
   These are decoded back to pixel coordinates on the original image.

4. NON-MAXIMUM SUPPRESSION (NMS)
   Multiple overlapping boxes for the same object are filtered by:
     - Keeping only boxes with confidence ≥ threshold (default 0.25)
     - Computing IoU between overlapping boxes
     - Suppressing boxes with IoU ≥ 0.45 (keeping highest confidence)

5. OUTPUT
   Final predictions: list of [x1,y1,x2,y2, confidence, class_id]

Confidence threshold effect
────────────────────────────
  High threshold (0.7+) → fewer but more certain detections → higher precision
  Low threshold (0.1)   → more detections, including uncertain → higher recall
  Default (0.25)        → balanced for agricultural use

Author  : Your Name
Project : Plant Disease YOLOv8
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# ── Colour palette (BGR) per class index ─────────────────────
CLASS_COLOURS_BGR: List[Tuple[int, int, int]] = [
    (  0, 200,   0),   # 0  Healthy
    (  0,   0, 220),   # 1  Bacterial Spot
    (  0, 130, 255),   # 2  Early Blight
    (255,   0,   0),   # 3  Late Blight
    (200,   0, 180),   # 4  Leaf Mold
    (  0, 230, 230),   # 5  Septoria Leaf Spot
    (220, 190,   0),   # 6  Spider Mites
    (180,  80, 255),   # 7  Target Spot
    (130, 230,  50),   # 8  TYLCV
    (  0, 150, 255),   # 9  Mosaic Virus
]

# ── Human-readable disease info ───────────────────────────────
DISEASE_INFO: Dict[str, str] = {
    "Healthy":            "No disease detected. Plant appears healthy.",
    "Bacterial_Spot":     "Bacterial infection causing dark water-soaked spots.",
    "Early_Blight":       "Fungal disease (Alternaria solani). Target-ring lesions.",
    "Late_Blight":        "Oomycete (Phytophthora infestans). Rapid devastating spread.",
    "Leaf_Mold":          "Fungal disease in humid conditions. Pale patches, mold underside.",
    "Septoria_Leaf_Spot": "Fungal (Septoria lycopersici). Small spots with dark borders.",
    "Spider_Mites":       "Arachnid infestation. Stippled, bronzed leaves.",
    "Target_Spot":        "Fungal (Corynespora cassiicola). Circular concentric lesions.",
    "TYLCV":              "Tomato Yellow Leaf Curl Virus. Upward curling, yellowing.",
    "Mosaic_Virus":       "Viral infection causing mosaic discolouration patterns.",
}


# ════════════════════════════════════════════════════════════
# DATA CLASSES
# ════════════════════════════════════════════════════════════

@dataclass
class Detection:
    """Single bounding box detection result."""
    class_id:   int
    class_name: str
    confidence: float
    x1: int; y1: int; x2: int; y2: int

    @property
    def box_wh(self) -> Tuple[int, int]:
        return self.x2 - self.x1, self.y2 - self.y1

    @property
    def colour_bgr(self) -> Tuple[int, int, int]:
        return CLASS_COLOURS_BGR[self.class_id % len(CLASS_COLOURS_BGR)]

    @property
    def info(self) -> str:
        key = self.class_name.replace(" ", "_")
        return DISEASE_INFO.get(key, "No additional information available.")


@dataclass
class PredictionResult:
    """Complete prediction result for one image."""
    image_path:     str
    detections:     List[Detection]
    inference_ms:   float
    image_hw:       Tuple[int, int]          # (height, width)
    annotated_image: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def n_detections(self) -> int:
        return len(self.detections)

    @property
    def dominant_disease(self) -> Optional[str]:
        """Return name of highest-confidence detection."""
        if not self.detections:
            return None
        return max(self.detections, key=lambda d: d.confidence).class_name

    @property
    def summary(self) -> str:
        if not self.detections:
            return "No disease detected."
        lines = [f"• {d.class_name}: {d.confidence:.1%}" for d in self.detections]
        return "\n".join(lines)


# ════════════════════════════════════════════════════════════
# INFERENCE ENGINE
# ════════════════════════════════════════════════════════════

class PlantDiseaseDetector:
    """
    YOLOv8-based plant disease detector.

    Wraps Ultralytics YOLO with:
    - Lazy model loading (loads once, reuses)
    - Automatic GPU/CPU device selection
    - Structured output as PredictionResult dataclasses
    - Image annotation with bounding boxes and labels

    Usage:
        detector = PlantDiseaseDetector("models/weights/best.pt")
        result   = detector.predict("leaf.jpg")
        cv2.imwrite("output.jpg", result.annotated_image)
    """

    def __init__(
        self,
        weights:    str,
        conf:       float = 0.25,
        iou:        float = 0.45,
        imgsz:      int   = 640,
        device:     str   = "",
        half:       bool  = False,
    ):
        """
        Args:
            weights : Path to .pt weights file.
            conf    : Confidence threshold (0–1). Lower = more detections.
            iou     : NMS IoU threshold. Higher = fewer merged boxes.
            imgsz   : Inference resolution (square). Must match training.
            device  : '' = auto, '0' = GPU 0, 'cpu' = CPU, 'mps' = Apple Silicon.
            half    : FP16 inference (GPU only, ~2× speedup, minor accuracy cost).
        """
        self.weights = str(weights)
        self.conf    = conf
        self.iou     = iou
        self.imgsz   = imgsz
        self.device  = device or self._auto_device()
        self.half    = half and "cuda" in self.device

        self._model  = None   # Lazy-loaded on first call
        self._names: Dict[int, str] = {}

    @staticmethod
    def _auto_device() -> str:
        """Select best available device automatically."""
        try:
            import torch
            if torch.cuda.is_available():
                return "0"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _load_model(self) -> None:
        """Load YOLO model on first call (lazy init)."""
        if self._model is not None:
            return
        from ultralytics import YOLO
        self._model  = YOLO(self.weights)
        self._names  = self._model.names   # {0: 'Healthy', …}

    @property
    def class_names(self) -> Dict[int, str]:
        self._load_model()
        return self._names

    # ── Core prediction ───────────────────────────────────────

    def predict(
        self,
        source,                          # str path, np.ndarray, or PIL Image
        annotate: bool = True,
    ) -> PredictionResult:
        """
        Run inference on a single image.

        Args:
            source   : Image path, numpy BGR array, or PIL Image.
            annotate : If True, draw bounding boxes on annotated_image.

        Returns:
            PredictionResult with detections and (optionally) annotated image.
        """
        self._load_model()

        # Resolve image path string for tracking
        if isinstance(source, (str, Path)):
            img_path = str(source)
            image    = cv2.imread(img_path)
        elif isinstance(source, np.ndarray):
            img_path = "array_input"
            image    = source.copy()
        else:
            # PIL Image
            import numpy as np as _np
            img_path = "pil_input"
            image    = cv2.cvtColor(_np.array(source), cv2.COLOR_RGB2BGR)

        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")

        h, w = image.shape[:2]

        # ── Run YOLO inference (timed) ────────────────────────
        t0      = time.perf_counter()
        results = self._model.predict(
            source  = source if not isinstance(source, np.ndarray) else image,
            conf    = self.conf,
            iou     = self.iou,
            imgsz   = self.imgsz,
            device  = self.device,
            half    = self.half,
            verbose = False,
        )
        inf_ms = round((time.perf_counter() - t0) * 1000, 1)

        # ── Parse detections ──────────────────────────────────
        detections: List[Detection] = []
        for result in results:
            for box in result.boxes:
                cls_id  = int(box.cls[0])
                conf    = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append(Detection(
                    class_id   = cls_id,
                    class_name = self._names.get(cls_id, f"class_{cls_id}"),
                    confidence = round(conf, 4),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                ))

        # Sort by confidence (highest first)
        detections.sort(key=lambda d: d.confidence, reverse=True)

        # ── Annotate ──────────────────────────────────────────
        annotated = self.annotate_image(image, detections) if annotate else None

        return PredictionResult(
            image_path      = img_path,
            detections      = detections,
            inference_ms    = inf_ms,
            image_hw        = (h, w),
            annotated_image = annotated,
        )

    def predict_batch(self, sources: list, annotate: bool = True) -> List[PredictionResult]:
        """Run inference on a list of images."""
        return [self.predict(s, annotate=annotate) for s in sources]

    # ── Annotation ────────────────────────────────────────────

    def annotate_image(
        self,
        image:      np.ndarray,
        detections: List[Detection],
    ) -> np.ndarray:
        """
        Draw bounding boxes, class labels, and confidence scores on image.

        How boxes are drawn:
          1. A filled rectangle is drawn for the label background.
          2. The class colour (unique per disease) fills the rectangle.
          3. White text shows: <ClassName>  <conf%>
          4. The bounding box border uses the same class colour.

        Args:
            image      : BGR numpy array (original, not modified in-place).
            detections : List of Detection objects.

        Returns:
            Annotated BGR numpy array.
        """
        ann  = image.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX

        for det in detections:
            colour = det.colour_bgr
            label  = f"{det.class_name}  {det.confidence:.1%}"

            # Bounding box
            cv2.rectangle(ann, (det.x1, det.y1), (det.x2, det.y2),
                          colour, thickness=2)

            # Label background
            scale, thick = 0.55, 1
            (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
            bg_y1 = max(0, det.y1 - th - 10)
            cv2.rectangle(ann,
                          (det.x1, bg_y1),
                          (det.x1 + tw + 6, det.y1),
                          colour, -1)

            # Label text
            cv2.putText(ann, label,
                        (det.x1 + 3, det.y1 - 4),
                        font, scale, (255, 255, 255), thick,
                        cv2.LINE_AA)

        return ann

    # ── Side-by-side comparison ───────────────────────────────

    @staticmethod
    def side_by_side(original: np.ndarray, annotated: np.ndarray,
                     target_height: int = 480) -> np.ndarray:
        """
        Create a side-by-side comparison: [Original | Detected].

        Both images are resized to target_height while preserving
        aspect ratio, then concatenated horizontally with a divider line.
        """
        def _resize_h(img: np.ndarray, h: int) -> np.ndarray:
            ratio = h / img.shape[0]
            w_new = int(img.shape[1] * ratio)
            return cv2.resize(img, (w_new, h))

        left  = _resize_h(original,  target_height)
        right = _resize_h(annotated, target_height)

        # Add title bars
        bar   = np.zeros((30, left.shape[1], 3), dtype=np.uint8)
        bar2  = np.zeros((30, right.shape[1], 3), dtype=np.uint8)
        cv2.putText(bar,  "Original",  (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(bar2, "Detected",  (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (200, 200, 200), 1, cv2.LINE_AA)
        left_full  = np.vstack([bar,  left])
        right_full = np.vstack([bar2, right])

        # Divider
        divider = np.full((left_full.shape[0], 4, 3), 80, dtype=np.uint8)
        return np.hstack([left_full, divider, right_full])

    # ── Model info ────────────────────────────────────────────

    def model_info(self) -> dict:
        """Return model metadata."""
        self._load_model()
        w_path = Path(self.weights)
        return {
            "weights":    self.weights,
            "file_mb":    round(w_path.stat().st_size / 1e6, 2) if w_path.exists() else None,
            "device":     self.device,
            "conf":       self.conf,
            "iou":        self.iou,
            "classes":    self._names,
            "n_classes":  len(self._names),
        }
