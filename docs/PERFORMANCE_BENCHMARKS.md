# ⚡ Performance Benchmarks

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## 1. Benchmark Methodology

All benchmarks are run using `src/benchmark.py` with the following protocol:

| Parameter | Value |
|-----------|-------|
| Warmup runs (discarded) | 20 |
| Measured runs | 100 |
| Image resolution | 640 × 640 |
| Input format | JPEG (quality 92) |
| Metric: latency | Mean ± std (ms) per image |
| Metric: FPS | 1000 / mean_ms |
| Metric: p95 | 95th percentile latency |

```bash
# Reproduce benchmarks
python src/benchmark.py --all --device 0    # GPU
python src/benchmark.py --all --device cpu  # CPU
```

---

## 2. Speed Benchmarks

> Fill after running `python src/benchmark.py --all`

### 2.1 GPU Inference (NVIDIA T4 / RTX 3060 / equivalent)

| Model | Size (MB) | Mean (ms) | Std (ms) | p50 (ms) | p95 (ms) | FPS |
|-------|-----------|-----------|----------|----------|----------|-----|
| YOLOv8n Baseline | — | — | — | — | — | — |
| YOLOv8n Augmented | — | — | — | — | — | — |
| YOLOv8s Baseline | — | — | — | — | — | — |
| YOLOv8s Augmented | — | — | — | — | — | — |

**Hardware:** _____________  
**Driver / CUDA:** _____________

### 2.2 CPU Inference (Intel i7 / Apple M-series / equivalent)

| Model | Mean (ms) | p95 (ms) | FPS |
|-------|-----------|----------|-----|
| YOLOv8n Baseline | — | — | — |
| YOLOv8n Augmented | — | — | — |
| YOLOv8s Baseline | — | — | — |
| YOLOv8s Augmented | — | — | — |

**Hardware:** _____________

---

## 3. Reference Speed Benchmarks (Ultralytics Published)

For comparison with published hardware:

| Model | Params (M) | GFLOPs | T4 TensorRT (ms) | CPU ONNX (ms) |
|-------|------------|--------|-----------------|---------------|
| YOLOv8n | 3.2 | 8.7 | 0.99 | 80.4 |
| YOLOv8s | 11.2 | 28.6 | 1.20 | 128.4 |
| YOLOv8m | 25.9 | 78.9 | 1.83 | 234.7 |
| YOLOv8l | 43.7 | 165.2 | 2.39 | 375.2 |
| YOLOv8x | 68.2 | 257.8 | 3.53 | 479.1 |

> Source: [Ultralytics YOLOv8 Docs](https://docs.ultralytics.com/models/yolov8)  
> Measured at 640×640, batch=1, without TensorRT optimisation our results will differ.

---

## 4. Model Size Comparison

| Model | Parameters | File Size | Notes |
|-------|-----------|-----------|-------|
| YOLOv8n | 3.2M | ~6 MB | Edge/IoT deployable |
| YOLOv8s | 11.2M | ~22 MB | Mobile friendly |
| YOLOv8m | 25.9M | ~52 MB | Server recommended |
| ResNet-50 (baseline) | 25.6M | ~98 MB | Reference comparison |
| EfficientDet-D0 | 3.9M | ~15 MB | Alternative |

---

## 5. Accuracy vs Speed Tradeoff

> Generated automatically by `python src/plot_results.py --tradeoff results/evaluation_summary.csv`

![Speed-Accuracy Tradeoff](../results/comparison/accuracy_speed_tradeoff.png)

*X-axis: inference time (ms/image) — lower is faster.*  
*Y-axis: mAP@50 — higher is more accurate.*  
*Bubble size proportional to mAP@50-95.*

**Target operating zone for edge deployment:** < 33 ms/image AND mAP@50 > 0.70

---

## 6. Deployment Suitability Matrix

| Deployment Target | Required FPS | Max Latency | RAM Budget | Recommended Model |
|---|---|---|---|---|
| IoT Field Camera | 5–10 | 200 ms | 256 MB | YOLOv8n + aug |
| Android / iOS App | 10–15 | 100 ms | 512 MB | YOLOv8n + aug |
| Raspberry Pi 4 | 2–5 | 500 ms | 2 GB | YOLOv8n + aug |
| NVIDIA Jetson Nano | 15–20 | 67 ms | 4 GB | YOLOv8s + aug |
| Laptop / Server CPU | 20–30 | 50 ms | 8 GB | YOLOv8s + aug |
| Cloud API (GPU) | 30+ | 33 ms | Unlimited | YOLOv8s/m + aug |

---

## 7. Export & Optimization Options

YOLOv8 models can be exported to faster runtimes:

```bash
from ultralytics import YOLO

model = YOLO("models/weights/yolov8n_augmented_best.pt")

# ONNX — cross-platform, works on CPU/GPU
model.export(format="onnx", simplify=True, opset=17)

# TensorRT — fastest on NVIDIA GPUs (requires TensorRT installed)
model.export(format="engine", half=True)

# TFLite — Android / embedded Linux / Raspberry Pi
model.export(format="tflite", imgsz=320)

# CoreML — iPhone / Mac (Apple Silicon)
model.export(format="coreml")
```

**Typical speedup factors after export:**

| Format | Speedup vs PyTorch | Notes |
|--------|-------------------|-------|
| ONNX (CPU) | 1.5–2× | Best cross-platform option |
| TensorRT FP32 | 2–3× | NVIDIA GPU required |
| TensorRT FP16 | 3–5× | Minor accuracy loss |
| TFLite INT8 | 4–6× | Quantization-aware training recommended |
| CoreML | 2–4× | Apple Neural Engine acceleration |

---

## 8. Memory Profiling

> Run with: `python src/benchmark.py --experiment yolov8n_augmented`

| Model | Peak GPU VRAM | Peak CPU RAM | Notes |
|-------|--------------|-------------|-------|
| YOLOv8n | ~1.8 GB | ~400 MB | Training batch=16 |
| YOLOv8s | ~3.2 GB | ~700 MB | Training batch=16 |
| YOLOv8n (inference) | ~0.4 GB | ~200 MB | Batch=1 |
| YOLOv8s (inference) | ~0.6 GB | ~350 MB | Batch=1 |

*Actual values depend on hardware; fill from your runs.*

---

## 9. IEEE-Format Performance Table

For inclusion in a research paper (fill with your results):

```
TABLE I
PERFORMANCE COMPARISON OF YOLOV8 VARIANTS ON PLANT DISEASE DETECTION
─────────────────────────────────────────────────────────────────────────
Method           | Params | mAP@50 | mAP@50-95 | FPS (GPU) | FPS (CPU)
─────────────────────────────────────────────────────────────────────────
YOLOv8n Baseline |  3.2M  |   —    |     —     |     —     |     —
YOLOv8n Augment. |  3.2M  |   —    |     —     |     —     |     —
YOLOv8s Baseline | 11.2M  |   —    |     —     |     —     |     —
YOLOv8s Augment. | 11.2M  |   —    |     —     |     —     |     —
─────────────────────────────────────────────────────────────────────────
Bold = best per column. GPU: NVIDIA T4. CPU: Intel Core i7-10750H.
FPS measured at batch=1, imgsz=640, without TensorRT optimisation.
```

---

## 10. Future Optimization Directions

### Short-term (< 1 week effort)
- Export YOLOv8n to ONNX and TFLite for edge deployment
- Apply FP16 half-precision inference on GPU (2× speedup, <0.5% mAP drop)
- Use Ultralytics TTA for 2–4% mAP gain at 3× latency cost

### Medium-term (research contribution)
- Knowledge distillation: train tiny custom detector from YOLOv8s teacher
- Pruning: remove low-magnitude channels (target 50% FLOP reduction)
- Quantization-aware training: INT8 with <2% mAP drop

### Long-term (publication potential)
- Domain adaptation with few-shot field images using contrastive learning
- Online learning: model adapts to new conditions seen in deployment
- Multi-task model: disease detection + severity grading in one pass

---

*For experiment setup, see [TRAINING_GUIDE.md](TRAINING_GUIDE.md).*  
*For robustness analysis, see [ROBUSTNESS_ANALYSIS.md](ROBUSTNESS_ANALYSIS.md).*
