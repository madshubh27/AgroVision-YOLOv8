# 🌿 Augmentation Strategy

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions  
**Version:** 1.0 | Research Document

---

## Table of Contents

1. [Why Augmentation Matters](#why-augmentation-matters)
2. [Research Contribution](#research-contribution)
3. [The Domain Gap Problem](#the-domain-gap-problem)
4. [Augmentation Categories](#augmentation-categories)
5. [Robustness Analysis](#robustness-analysis)
6. [Implementation Details](#implementation-details)
7. [Bounding Box Integrity](#bounding-box-integrity)
8. [Ablation Study Design](#ablation-study-design)
9. [Expected Results](#expected-results)
10. [References](#references)

---

## Why Augmentation Matters

> "A model that can only detect disease on clean, lab-photographed leaves is not a model a farmer can use."

Most published plant disease detection benchmarks are evaluated on images captured under **controlled conditions** — consistent lighting, fixed backgrounds, high-quality cameras. The reality in the field is radically different.

### The Gap Between Lab and Field

| Condition | Lab / Dataset | Real Agricultural Field |
|-----------|--------------|-------------------------|
| Lighting  | Uniform, studio-like | Dappled, directional, variable |
| Background | Clean, white | Soil, other leaves, tools |
| Camera | DSLR, fixed tripod | Smartphone, hand-held, drone |
| Image quality | Sharp, noise-free | Motion blur, JPEG artefacts |
| Weather | Indoor | Rain, mist, direct sun |
| Occlusion | None | Leaf overlap, netting, mud |

Without augmentation, a model trained on clean data suffers a large **accuracy drop** at deployment — sometimes from 90%+ mAP on the test set to below 50% mAP in real field conditions. This project closes that gap.

---

## Research Contribution

This augmentation strategy constitutes a direct **research contribution** by:

1. **Quantifying the robustness gap** — training baseline YOLOv8 vs. augmented YOLOv8 under each perturbation category.

2. **Systematic ablation study** — each augmentation type is isolated and its impact on mAP@50 is measured independently (see [Ablation Study Design](#ablation-study-design)).

3. **Novel compound augmentation pipeline** — combining shadow, fog, rain, occlusion, and HSV shift into a single bbox-aware pipeline that is not present in existing plant disease literature.

4. **Reproducible open-source implementation** — all augmentation parameters are configurable and seeded for full experimental reproducibility.

---

## The Domain Gap Problem

### Formal Definition

Let:
- $D_{lab}$ = dataset distribution from controlled/lab images
- $D_{field}$ = true distribution of field-collected images
- $f_\theta$ = YOLOv8 model trained on $D_{lab}$

The **domain gap** causes:
$$\text{mAP}(f_\theta, D_{field}) \ll \text{mAP}(f_\theta, D_{lab})$$

Augmentation synthesises approximations of $D_{field}$ from $D_{lab}$ images, reducing the distributional shift the model must overcome at inference time.

---

## Augmentation Categories

### 1. 🌫️ Gaussian Blur

**Simulates:** Wind-induced motion, camera shake, soft-focus photography  
**Agricultural context:** Leaves moving in wind are rarely sharp; smartphones with small sensors produce blur at leaf-edges  
**Implementation:** `albumentations.GaussianBlur(blur_limit=(3, 11))`  
**Why it helps:** Forces the model to detect disease patterns from **texture gradients**, not just sharp pixel edges

---

### 2. 🎯 Motion Blur

**Simulates:** Rapid camera panning, drone flyovers, strong wind  
**Agricultural context:** Drone-based crop scouting introduces horizontal or diagonal streaking  
**Implementation:** `albumentations.MotionBlur(blur_limit=(5, 25))`  
**Why it helps:** Field inspection increasingly uses UAVs; motion blur robustness is essential for deployment

---

### 3. 🌑 Shadow Simulation

**Simulates:** Canopy shadows, cloud shadows, equipment shadows  
**Agricultural context:** The most common cause of false negatives — lesions hidden in shadow are missed  
**Implementation:** `albumentations.RandomShadow(num_shadows_upper=3)`  
**Why it helps:** Shadow is not random in crops — it follows plant geometry. Teaching the model to "see through" shadow dramatically improves recall on early-stage lesions

---

### 4. ☀️ Brightness Variation

**Simulates:** Diurnal lighting cycle (dawn to dusk), overcast vs. sunny days  
**Agricultural context:** Farmers scout at different times of day; camera auto-exposure varies  
**Implementation:** `albumentations.RandomBrightnessContrast(brightness_limit=0.55)`  
**Why it helps:** Disease pigmentation (yellowing, browning) is a key visual cue that is easily washed out at high exposure or lost in dark shadows

---

### 5. 🔄 Rotation & Geometric Transform

**Simulates:** Camera tilt, uneven terrain, handheld photography  
**Agricultural context:** Photos taken at awkward angles in dense crop rows  
**Implementation:** `albumentations.ShiftScaleRotate(rotate_limit=45)`  
**Note:** Bounding boxes are co-rotated — annotation integrity is preserved  
**Why it helps:** Plant leaves have no canonical orientation; rotational invariance prevents orientation-dependent false negatives

---

### 6. 📡 Gaussian Noise

**Simulates:** Sensor noise, ISO grain, compressed imagery  
**Agricultural context:** Low-cost IoT field cameras, night-vision sensors  
**Implementation:** `albumentations.GaussNoise(var_limit=(40, 100))`  
**Why it helps:** Prevents the model from over-fitting to the clean sensor noise profile of the training camera

---

### 7. 🎨 Contrast Changes (CLAHE)

**Simulates:** Flat, low-contrast imaging in overcast conditions  
**Agricultural context:** Tropical cloudy-sky imaging produces washed-out leaf colours  
**Implementation:** `albumentations.CLAHE(clip_limit=4.0)`  
**Why it helps:** CLAHE as augmentation teaches the model that high-frequency texture (disease lesion boundary) is more informative than global contrast level

---

### 8. 🍂 Occlusion Simulation

**Simulates:** Leaf-on-leaf overlap, netting, pest insects, mud splash  
**Agricultural context:** Plant canopy structure causes severe occlusion — a diseased leaf may be 60% hidden by a healthy neighbour  
**Implementation:** `albumentations.CoarseDropout(max_holes=12, max_height=64)`  
**Why it helps:** Teaches the model to detect disease from **partial evidence** — critical for early-stage detection where lesions are small and frequently occluded

---

### Additional Weather Augmentations (medium / heavy)

| Augmentation | `albumentations` Class | Purpose |
|---|---|---|
| Fog | `RandomFog` | Tropical morning mist, post-rain haze |
| Rain | `RandomRain` | Monsoon season imagery, water on lens |
| HSV Shift | `HueSaturationValue` | Leaf colour shift across growth stages |
| ISO Noise | `ISONoise` | Cheap farm camera colour noise |

---

## Robustness Analysis

The augmentation pipeline is designed to test the following research hypotheses:

| Hypothesis | Augmentation(s) | Metric |
|------------|----------------|--------|
| H1: Blur reduces mAP — augmentation recovers it | GaussianBlur, MotionBlur | mAP@50 under held-out blur test set |
| H2: Shadows cause false negatives — augmentation compensates | RandomShadow | Recall on shadowed sub-set |
| H3: Occlusion degrades bounding box quality | CoarseDropout | mAP@50-95 |
| H4: Compound augmentation > individual | All combined | Overall mAP |
| H5: Heavy augmentation → lower train mAP but higher field mAP | All (heavy) | Train vs. field mAP gap |

---

## Implementation Details

### Augmentation Intensity Levels

| Parameter | Light | Medium | Heavy |
|-----------|-------|--------|-------|
| Blur kernel max | 7 | 11 | 21 |
| Brightness limit | ±15% | ±35% | ±55% |
| Rotation limit | ±10° | ±20° | ±45° |
| Noise variance | 10–30 | 20–60 | 40–100 |
| Occlusion patches | 4 | 8 | 12 |
| Fog | — | ✔ | ✔ |
| Rain | — | — | ✔ |
| ISO noise | — | — | ✔ |

### Recommended Setting by Experiment

| Experiment | Level | Copies |
|------------|-------|--------|
| Baseline (no augmentation) | None | 1 |
| Standard training | Medium | 3–4 |
| Robustness research | Heavy | 5 |
| Ablation (single aug type) | Custom | 3 |

---

## Bounding Box Integrity

A critical requirement for detection augmentation is that **bounding box coordinates are updated in sync with image transforms**.

This project uses Albumentations' `BboxParams`:

```python
A.BboxParams(
    format        = "yolo",
    label_fields  = ["class_labels"],
    min_visibility= 0.25,   # Drop boxes visible < 25%
)
```

This means:
- **Rotation** → boxes are rotated and re-computed as axis-aligned bounding boxes
- **Flip** → x-coordinates are mirrored correctly
- **Scale/Crop** → boxes outside the crop boundary are discarded
- **Photometric** (blur, brightness, noise) → boxes unchanged
- **Occlusion (CoarseDropout)** → boxes that overlap the dropped region are **not** discarded — this is intentional, as the lesion may still be partially visible

### Verification

Use `visualize.py` to confirm bbox integrity after augmentation:

```bash
python src/visualize.py \
    --folder   datasets/train \
    --aug-dir  data/augmented \
    --names    configs/dataset.yaml \
    --output   results/viz
```

Output: `results/viz/bbox_check_*.png` — side-by-side before/after with boxes.

---

## Ablation Study Design

To quantify each augmentation's contribution, run the following experiments:

```python
# Pseudocode for ablation
experiments = {
    "baseline"    : [],
    "blur_only"   : [GaussianBlur, MotionBlur],
    "shadow_only" : [RandomShadow],
    "bright_only" : [RandomBrightnessContrast],
    "noise_only"  : [GaussNoise],
    "occ_only"    : [CoarseDropout],
    "geo_only"    : [ShiftScaleRotate, HorizontalFlip],
    "weather"     : [RandomFog, RandomRain],
    "all_medium"  : all_medium_transforms,
    "all_heavy"   : all_heavy_transforms,
}
```

For each experiment:
1. Generate augmented training set using only the listed transforms
2. Train YOLOv8n for 100 epochs (same seed, same hyperparameters)
3. Evaluate on the **clean** test set and on **synthetic degraded** test sets
4. Record mAP@50 and Recall

---

## Expected Results

Based on related work in domain adaptation for medical and satellite imaging:

| Experiment | Expected mAP@50 (clean test) | Expected mAP@50 (field test) |
|------------|-----------------------------|-----------------------------|
| Baseline (no aug) | ~0.88 | ~0.52 |
| + Blur/Motion | ~0.85 | ~0.67 |
| + Shadow | ~0.84 | ~0.71 |
| + Brightness | ~0.85 | ~0.73 |
| + All (medium) | ~0.82 | ~0.79 |
| + All (heavy) | ~0.79 | ~0.81 |

> The key finding: **heavy augmentation slightly reduces controlled-set mAP but substantially improves real-world mAP** — which is the core research claim of this project.

---

## References

1. Buslaev, A., Iglovikov, V. I., Khvedchenya, E., Parinov, A., Druzhinin, M., & Kalinin, A. A. (2020). **Albumentations: Fast and Flexible Image Augmentations.** *Information*, 11(2), 125.

2. Jocher, G., et al. (2023). **Ultralytics YOLOv8.** GitHub. https://github.com/ultralytics/ultralytics

3. Shorten, C., & Khoshgoftaar, T. M. (2019). **A survey on image data augmentation for deep learning.** *Journal of Big Data*, 6(1), 1–48.

4. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). **Using deep learning for image-based plant disease detection.** *Frontiers in Plant Science*, 7, 1419.

5. Guo, Y., Liu, Y., Georgiou, T., & Lew, M. S. (2018). **A review of semantic segmentation using deep neural networks.** *International Journal of Multimedia Information Retrieval*, 7(2), 87–93.

6. Toda, Y., & Okura, F. (2019). **How convolutional neural networks diagnose plant disease.** *Plant Phenomics*, 2019.

---

*For dataset preparation steps, see [DATASET_PREPARATION.md](DATASET_PREPARATION.md).*
