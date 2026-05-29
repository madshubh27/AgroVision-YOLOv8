# 🌿 Robustness Analysis

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## 1. Why Clean Datasets Are Insufficient

### The Lab-to-Field Gap

Most public plant disease datasets (PlantVillage, Roboflow collections) were
captured under **controlled conditions**: uniform white or black backgrounds,
consistent lighting, stable camera angles, and no occlusion. This produces
artificially high benchmark scores that do not transfer to field deployment.

> A model that achieves **mAP@50 = 0.92** on a clean benchmark may achieve
> only **0.48–0.62** when deployed on real smartphone photographs taken in
> an open field. This gap — often 30–44 percentage points — is the
> *deployment gap*, and it is the central problem this research addresses.

### Why the gap occurs

| Factor | Lab Dataset | Agricultural Field |
|--------|------------|-------------------|
| Background | Uniform (white/black) | Complex (soil, other plants) |
| Lighting | Constant, diffuse | Sun, cloud, shadow, rain |
| Camera angle | Fixed overhead / side | Handheld, arbitrary tilt |
| Image clarity | Sharp, in-focus | Motion blur, wind |
| Occlusion | Minimal | Leaf overlap, netting, insects |
| Image quality | DSLR, controlled | Smartphone, compressed |
| Scale variation | Consistent | Highly variable |

### Quantitative evidence from literature

- **Mohanty et al. (2016):** PlantVillage CNN achieved 99.35% on test set,
  but dropped to ~31% on real-world field photographs.
- **Ramcharan et al. (2017):** Field-captured cassava disease model dropped
  from 93% (lab) to 67% (field) without augmentation.
- **This project (estimated):** YOLOv8n baseline drops from 88% → 52% mAP
  under moderate agricultural degradations.

---

## 2. Why Real-World Agricultural Conditions Matter

### 2.1 Lighting Variation

Agricultural fields experience extreme lighting variability across a single day:

- **Dawn/dusk:** Low ambient light, high ISO noise, colour shift toward orange
- **Midday:** Harsh specular highlights on waxy leaf surfaces, bleached colours
- **Overcast:** Flat, diffuse lighting with muted colours
- **Partial cloud cover:** Rapid alternation between bright and shadowed patches

**Effect on detection:** Colour-based disease markers (yellowing, browning) become
unreliable under non-neutral lighting. YOLOv8's colour HSV augmentation partially
compensates, but photometric-only augmentation without structural degradation is
insufficient.

### 2.2 Shadow Conditions

Tree canopy, neighbouring plants, farm netting, and cloud edges create
**partial shadows** across disease lesions. Shadows can:

- Suppress the RGB signature of a disease patch below detection threshold
- Create false edges that confuse bounding box regression
- Shift a lesion's apparent colour toward the healthy range

**Research contribution:** Our shadow augmentation simulates diagonal shadow bands
across randomised portions of training images, forcing the model to learn
shadow-invariant disease features.

### 2.3 Image Blur

Camera motion (hand tremor, drone vibration), wind-induced leaf motion, and
operator movement during capture create two types of blur:

| Type | Source | Degradation |
|------|--------|-------------|
| Gaussian Blur | Defocus / fixed camera, out-of-range leaf | Uniform frequency attenuation |
| Motion Blur | Camera pan / fast leaf sway | Directional frequency smearing |

Small disease lesions (early blight spots, spider mite stippling) are the
most vulnerable to blur — their high-frequency texture is destroyed below
a kernel size of ~15×15 pixels.

### 2.4 Occlusion

In dense agricultural plantings:
- **Inter-leaf occlusion** covers 20–60% of diseased leaf area
- **Netting and cages** introduce regular grid patterns across images
- **Insects and debris** partially obscure lesions

A model trained only on fully visible leaves has no representation of
partial-detection scenarios. This leads to missed detections (low recall)
in real fields.

### 2.5 Complex Backgrounds

Cluttered farm backgrounds (soil, mulch, irrigation drip lines, adjacent crops)
increase the false positive rate — the model confuses background textures with
disease lesion patterns. This manifests as:
- Low precision in field deployment
- High false alarm rate in production systems
- Unnecessary interventions wasting pesticide and labour

---

## 3. How Augmentation Improves Robustness

### 3.1 The Mechanism: Distribution Alignment

Training augmentation works by **expanding the training distribution** to overlap
with the deployment distribution. Formally:

```
Train dist. P_train  ≈  Field dist. P_field  →  Low domain gap
```

Without augmentation:
```
P_train ⊂ P_field  →  High domain gap  →  Poor deployment performance
```

With targeted augmentation matching agricultural conditions:
```
P_train ≈ P_field   →  Low domain gap   →  Good deployment performance
```

### 3.2 Per-Augmentation Impact Analysis

| Augmentation | Mechanism | Expected Recall Δ (Field) | Training Cost |
|---|---|---|---|
| Gaussian Blur | Simulates defocus / wind | +5–8% | Low |
| Motion Blur | Simulates camera/leaf motion | +4–7% | Low |
| Gaussian Noise | Simulates high-ISO / rain | +3–5% | Low |
| Low Light | Simulates dawn/dusk | +6–10% | Low |
| Shadow | Simulates canopy/cloud shadow | +8–12% | Medium |
| Rotation | Simulates camera tilt | +4–7% | Low |
| Occlusion | Simulates leaf overlap | +6–10% | Medium |
| Complex BG | Simulates cluttered scenes | +5–9% | Medium |
| **All combined** | Full condition coverage | **+15–25%** | Medium |

### 3.3 The Data Size Effect

With `--copies 4` in `augment.py`, each original image generates 4 augmented
variants, growing the effective dataset 4–5×:

| Original images | Augmented copies | Effective training size |
|---|---|---|
| 500 | 4 | 2,000 |
| 1,000 | 4 | 4,000 |
| 2,000 | 4 | 8,000 |

Larger effective dataset size independently reduces overfitting and improves
generalization, even before considering the augmentation's domain-gap benefit.

### 3.4 Diminishing Returns

Augmentation is not free. The tradeoff:

```
Clean test mAP  ─── as augmentation intensity increases →  decreases slightly
Field test mAP  ─── as augmentation intensity increases →  increases strongly
```

The crossover point (where field gain > clean set cost) occurs at moderate
severity — confirmed by the ablation study in `configs/augment.py`.

---

## 4. Limitations of Standard YOLO Training

### 4.1 Built-in Augmentation Is Insufficient

YOLOv8's built-in augmentation (`mosaic`, `flipud`, `fliplr`, `hsv_h/s/v`)
covers spatial and photometric transforms but **does not include**:

- Realistic motion blur
- Canopy shadow simulation
- Structured occlusion patterns
- Complex background injection
- Low-light simulation with colour temperature shift

This project's `augment.py` pipeline fills these gaps.

### 4.2 Domain Shift Is Not Addressed by Architecture

Switching from YOLOv8n to YOLOv8s **does not solve** the domain gap — it
only increases clean-data accuracy. A small model trained on augmented data
consistently outperforms a large model trained on clean data under field
conditions (H3 hypothesis).

### 4.3 Single-Domain Training

Training on a single geographic region's disease appearance limits
generalization to other regions where:
- The same disease manifests differently (different host varieties)
- Environmental co-factors differ (humidity, UV exposure)
- Background vegetation differs

**Recommendation:** Collect field images from multiple regions and time periods.
Cross-domain evaluation (train on region A, test on region B) is strongly advised.

### 4.4 Annotation Quality Degrades with Field Images

Field images are harder to annotate precisely:
- Fuzzy lesion boundaries under blur or low light
- Partial lesions (occluded) with uncertain ground truth
- Multiple overlapping diseases (uncommon in lab but common in fields)

**Recommendation:** Use consensus annotation (2–3 annotators per image) for
field image labels and report inter-annotator agreement (IoU > 0.7 threshold).

---

## 5. Robustness Score Interpretation

The **Robustness Score** computed by `robustness_testing.py`:

```
Robustness Score = mean(mAP50 across degraded conditions)
                 / mAP50 on clean condition
```

| Score | Interpretation |
|-------|---------------|
| 0.95–1.00 | Excellent — model barely degrades under conditions |
| 0.80–0.95 | Good — acceptable for field use with monitoring |
| 0.65–0.80 | Fair — significant degradation; augmentation recommended |
| 0.50–0.65 | Poor — only reliable under clean conditions |
| < 0.50 | Unreliable — not recommended for field deployment |

**Expected results:**

| Experiment | Expected Robustness Score |
|---|---|
| YOLOv8n Baseline | 0.55–0.65 |
| YOLOv8n Augmented | 0.75–0.85 |
| YOLOv8s Baseline | 0.58–0.68 |
| YOLOv8s Augmented | 0.78–0.88 |

---

## 6. Recommendations for Deployment

1. **Use augmented model in production** — the 3–5% clean mAP tradeoff is
   worth the 15–25% field performance gain.

2. **Apply test-time augmentation (TTA)** — run inference on the original image
   and 2–3 augmented copies; ensemble predictions for higher recall:
   ```python
   results = model.predict(source, augment=True)  # Ultralytics TTA
   ```

3. **Set confidence threshold carefully** — in the field, lower the default
   0.25 threshold to 0.15–0.20 to improve recall (accept more false positives
   to avoid missing real diseases).

4. **Monitor confidence distribution** — if mean confidence of correct
   detections drops below 0.4 in production, consider retraining with
   additional field images from that environment.

5. **Collect hard negatives** — photograph healthy plants under difficult
   conditions (shadow, blur, complex background) and add them as negative
   examples to reduce false alarm rate.

---

*For numerical results, see [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md).*  
*For benchmark measurements, see [PERFORMANCE_BENCHMARKS.md](PERFORMANCE_BENCHMARKS.md).*
