"""
config.py
─────────────────────────────────────────────────────────────
Central configuration hub for the plant disease YOLOv8 project.

All paths, hyperparameters, and experiment settings live here.
Import from any script:

    from config import CFG, EXPERIMENTS

Google Colab usage:
    # Override base path before importing config
    import config; config.CFG.BASE = "/content/drive/MyDrive/plant-disease"

Author  : Your Name
Project : Plant Disease YOLOv8
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional
import json, yaml, os


# ════════════════════════════════════════════════════════════
# PROJECT ROOT — auto-detects; override for Colab
# ════════════════════════════════════════════════════════════

def _find_root() -> Path:
    """Walk up from this file until we find README.md or configs/."""
    p = Path(__file__).resolve().parent
    for _ in range(5):
        if (p / "configs").exists() or (p / "README.md").exists():
            return p
        p = p.parent
    return Path(__file__).resolve().parent.parent


ROOT = Path(os.environ.get("PROJECT_ROOT", str(_find_root())))


# ════════════════════════════════════════════════════════════
# PATH CONFIGURATION
# ════════════════════════════════════════════════════════════

@dataclass
class Paths:
    """All project-wide directory and file paths."""

    # ── Project root ─────────────────────────────────────────
    root: Path = ROOT

    # ── Dataset paths ─────────────────────────────────────────
    data_yaml:        Path = ROOT / "configs" / "dataset.yaml"
    datasets_root:    Path = ROOT / "datasets"
    train_images:     Path = ROOT / "datasets" / "train" / "images"
    val_images:       Path = ROOT / "datasets" / "val"   / "images"
    test_images:      Path = ROOT / "datasets" / "test"  / "images"
    processed_root:   Path = ROOT / "data" / "processed"
    augmented_root:   Path = ROOT / "data" / "augmented"

    # ── Model weights ─────────────────────────────────────────
    models_dir:       Path = ROOT / "models"
    weights_dir:      Path = ROOT / "models" / "weights"

    # ── Experiment outputs ────────────────────────────────────
    experiments_dir:  Path = ROOT / "experiments"
    logs_dir:         Path = ROOT / "logs"

    # ── Results ───────────────────────────────────────────────
    results_dir:      Path = ROOT / "results"
    graphs_dir:       Path = ROOT / "results" / "graphs"
    confusion_dir:    Path = ROOT / "results" / "confusion_matrix"
    predictions_dir:  Path = ROOT / "results" / "predictions"
    comparison_dir:   Path = ROOT / "results" / "comparison"

    def make_all(self) -> None:
        """Create all directories that don't yet exist."""
        dirs = [
            self.datasets_root, self.weights_dir,
            self.experiments_dir, self.logs_dir,
            self.graphs_dir, self.confusion_dir,
            self.predictions_dir, self.comparison_dir,
            self.processed_root, self.augmented_root,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def experiment_dir(self, name: str) -> Path:
        """Return path to a named experiment directory."""
        p = self.experiments_dir / name
        p.mkdir(parents=True, exist_ok=True)
        return p


PATHS = Paths()


# ════════════════════════════════════════════════════════════
# MODEL CONFIGURATIONS
# ════════════════════════════════════════════════════════════

@dataclass
class ModelConfig:
    """
    Configuration for a single YOLOv8 model variant.

    Attributes:
        name         : Experiment identifier (used as folder name).
        weights      : Pretrained checkpoint to start from.
        description  : Human-readable description for reports.
        imgsz        : Input image resolution (square).
        device       : Training device ('cpu', '0', 'mps', or '' = auto).
    """
    name:        str
    weights:     str
    description: str
    imgsz:       int  = 640
    device:      str  = ""          # '' = Ultralytics auto-select


# Two primary model variants for this research
MODEL_YOLOV8N = ModelConfig(
    name        = "yolov8n",
    weights     = "yolov8n.pt",
    description = "YOLOv8 Nano — fastest, edge-deployable (3.2M params)",
    imgsz       = 640,
)

MODEL_YOLOV8S = ModelConfig(
    name        = "yolov8s",
    weights     = "yolov8s.pt",
    description = "YOLOv8 Small — balanced speed/accuracy (11.2M params)",
    imgsz       = 640,
)

ALL_MODELS: List[ModelConfig] = [MODEL_YOLOV8N, MODEL_YOLOV8S]


# ════════════════════════════════════════════════════════════
# TRAINING HYPERPARAMETERS
# ════════════════════════════════════════════════════════════

@dataclass
class TrainConfig:
    """
    YOLOv8 training hyperparameters.

    Best-practice defaults for plant disease detection.
    Adjust per ablation study as needed.
    """

    # ── Core ─────────────────────────────────────────────────
    epochs:         int   = 100
    batch:          int   = 16       # -1 for Ultralytics auto-batch
    workers:        int   = 4
    seed:           int   = 42       # Reproducibility

    # ── Optimiser ────────────────────────────────────────────
    optimizer:      str   = "AdamW"  # 'SGD' | 'Adam' | 'AdamW'
    lr0:            float = 1e-3     # Initial learning rate
    lrf:            float = 0.01     # Final LR factor (lr0 × lrf)
    momentum:       float = 0.937
    weight_decay:   float = 5e-4

    # ── Learning rate scheduler ───────────────────────────────
    warmup_epochs:  float = 3.0
    warmup_momentum:float = 0.8
    cos_lr:         bool  = True     # Cosine annealing LR schedule

    # ── Regularisation ────────────────────────────────────────
    dropout:        float = 0.0      # Classifier dropout (0 = off)
    label_smoothing:float = 0.0

    # ── Training tricks ───────────────────────────────────────
    amp:            bool  = True     # Automatic mixed precision
    patience:       int   = 30       # Early stopping (0 = off)
    save_period:    int   = 10       # Save checkpoint every N epochs
    pretrained:     bool  = True     # Transfer learning

    # ── Built-in YOLOv8 augmentation (on top of our pipeline) ─
    mosaic:         float = 1.0      # Mosaic probability
    mixup:          float = 0.1      # MixUp probability
    degrees:        float = 10.0     # Rotation degrees
    translate:      float = 0.1
    scale:          float = 0.5
    flipud:         float = 0.1
    fliplr:         float = 0.5
    hsv_h:          float = 0.015
    hsv_s:          float = 0.7
    hsv_v:          float = 0.4

    # ── Validation ────────────────────────────────────────────
    val:            bool  = True
    plots:          bool  = True     # Save training plots


TRAIN_CFG = TrainConfig()


# ════════════════════════════════════════════════════════════
# EVALUATION CONFIGURATION
# ════════════════════════════════════════════════════════════

@dataclass
class EvalConfig:
    """Inference and evaluation settings."""

    conf_threshold:     float = 0.25    # Confidence threshold
    iou_threshold:      float = 0.45    # NMS IoU threshold
    max_det:            int   = 300     # Max detections per image
    half_precision:     bool  = False   # FP16 inference (GPU only)
    n_timing_warmup:    int   = 10      # Warmup runs for timing
    n_timing_measure:   int   = 100     # Measured runs for inference speed


EVAL_CFG = EvalConfig()


# ════════════════════════════════════════════════════════════
# EXPERIMENT REGISTRY
# ════════════════════════════════════════════════════════════

# Maps experiment_name → (model_config, dataset_yaml, description)
EXPERIMENTS: Dict[str, dict] = {
    "yolov8n_baseline": {
        "model":       MODEL_YOLOV8N,
        "data_yaml":   str(PATHS.data_yaml),
        "description": "YOLOv8n trained on clean dataset (no augmentation)",
        "augmented":   False,
    },
    "yolov8s_baseline": {
        "model":       MODEL_YOLOV8S,
        "data_yaml":   str(PATHS.data_yaml),
        "description": "YOLOv8s trained on clean dataset (no augmentation)",
        "augmented":   False,
    },
    "yolov8n_augmented": {
        "model":       MODEL_YOLOV8N,
        "data_yaml":   str(PATHS.data_yaml),
        "description": "YOLOv8n trained on augmented dataset (medium level)",
        "augmented":   True,
    },
    "yolov8s_augmented": {
        "model":       MODEL_YOLOV8S,
        "data_yaml":   str(PATHS.data_yaml),
        "description": "YOLOv8s trained on augmented dataset (medium level)",
        "augmented":   True,
    },
}


# ════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ════════════════════════════════════════════════════════════

def save_config_snapshot(experiment_name: str) -> None:
    """
    Save a JSON snapshot of all config values for reproducibility.
    Saved alongside the experiment outputs.
    """
    exp_dir = PATHS.experiment_dir(experiment_name)
    snap = {
        "train":      asdict(TRAIN_CFG),
        "eval":       asdict(EVAL_CFG),
        "experiment": experiment_name,
    }
    # Convert Path objects to strings for JSON serialisation
    snap["train"] = {k: str(v) if isinstance(v, Path) else v
                     for k, v in snap["train"].items()}

    out = exp_dir / "config_snapshot.json"
    with open(out, "w") as f:
        json.dump(snap, f, indent=2)
    print(f"[config] Snapshot saved → {out}")


def get_best_weights(experiment_name: str) -> Optional[Path]:
    """
    Return path to best.pt for a given experiment, or None if not found.
    Checks both the experiment dir and models/weights/ fallback.
    """
    candidates = [
        PATHS.experiments_dir / experiment_name / "weights" / "best.pt",
        PATHS.weights_dir / f"{experiment_name}_best.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def print_config_summary() -> None:
    """Print a human-readable summary of the active configuration."""
    print("\n" + "=" * 55)
    print("  Plant Disease YOLOv8 — Configuration Summary")
    print("=" * 55)
    print(f"  Project root  : {ROOT}")
    print(f"  Dataset YAML  : {PATHS.data_yaml}")
    print(f"  Experiments   : {PATHS.experiments_dir}")
    print(f"  Results       : {PATHS.results_dir}")
    print()
    print("  Training Hyperparameters:")
    print(f"    Epochs       : {TRAIN_CFG.epochs}")
    print(f"    Batch size   : {TRAIN_CFG.batch}")
    print(f"    Optimizer    : {TRAIN_CFG.optimizer}")
    print(f"    LR (initial) : {TRAIN_CFG.lr0}")
    print(f"    AMP          : {TRAIN_CFG.amp}")
    print(f"    Early stop   : {TRAIN_CFG.patience} epochs")
    print()
    print("  Models configured:")
    for m in ALL_MODELS:
        print(f"    • {m.name:<12}  {m.description}")
    print()
    print("  Experiments registered:")
    for name, exp in EXPERIMENTS.items():
        aug = "augmented" if exp["augmented"] else "clean"
        print(f"    • {name:<25}  [{aug}]")
    print("=" * 55 + "\n")


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    PATHS.make_all()
    print_config_summary()
    save_config_snapshot("yolov8n_baseline")
    print("[config] All directories created. Configuration ready.")
