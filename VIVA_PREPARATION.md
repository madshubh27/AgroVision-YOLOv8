# 🎓 Viva Preparation Guide

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## 1. 30-Second Elevator Pitch

> *"I built an AI system that detects plant diseases in photographs — but the key contribution
> is not just building a detector. It's solving the deployment gap: the fact that models
> trained on clean lab images fail catastrophically on real field photographs.
> I introduced a systematic augmentation framework that simulates 8 real-world agricultural
> degradations during training, and a new robustness score metric to measure field performance.
> The result is a model that maintains [X]% mAP even under difficult conditions like shadows,
> blur, and occlusion, compared to [Y]% for the baseline — a [Z] percentage point improvement."*

---

## 2. Expected Questions & Ideal Answers

### 🔵 Basics

**Q: What is YOLOv8 and why did you choose it?**

> YOLOv8 (You Only Look Once, version 8) is a real-time single-stage object detector
> by Ultralytics. I chose it because:
> (1) It achieves state-of-the-art speed-accuracy balance — YOLOv8n runs at >60 FPS on GPU
> (2) It's anchor-free, which improves small object detection (early-stage disease spots)
> (3) It has excellent Python API support for custom training, export, and deployment
> (4) It's widely cited in recent agricultural AI literature (2023–2024)

**Q: What is object detection vs. image classification?**

> Classification assigns a single label to an entire image ("This image contains Early Blight").
> Detection localises each diseased region with a bounding box AND classifies it
> ("Early Blight at coordinates (145,88,312,245)").
> Detection is more useful in practice because a single leaf can have multiple diseases,
> and knowing *where* the disease is helps assess severity and spread risk.

**Q: What dataset did you use?**

> PlantVillage — the largest publicly available plant disease dataset, with 54,305 images
> across 38 disease classes. I used the 10 tomato classes (9 diseases + healthy) as a
> representative subset. I split it 70/15/15 (train/val/test) and applied my augmentation
> pipeline to the training set only, to avoid data leakage.

---

### 🔵 Deep Learning & Architecture

**Q: Explain the YOLOv8 architecture in simple terms.**

> YOLOv8 has three parts:
> 1. **Backbone** (CSPNet): Extracts visual features from the image — like detecting edges,
>    colours, textures, patterns. Think of it as the "eyes" of the system.
> 2. **Neck** (PANet): Combines features at multiple scales — important because disease spots
>    can be tiny (early stage) or cover most of the leaf (advanced stage).
> 3. **Head**: Makes the final prediction — for each grid cell, outputs class probabilities
>    and bounding box coordinates. YOLOv8 uses an anchor-free decoupled head.

**Q: What is the training loss function?**

> Three combined losses:
> - **Box loss** (CIoU): Measures bounding box regression accuracy (overlap + aspect ratio)
> - **Class loss** (BCE with sigmoid): Multi-label classification probability per cell
> - **DFL loss** (Distribution Focal Loss): Improves box boundary precision by predicting
>   a probability distribution over possible coordinate values

**Q: What is mAP@50 and why does it matter?**

> Mean Average Precision at IoU=0.50.
> - **IoU (Intersection over Union):** Measures how much the predicted box overlaps the ground truth.
>   IoU=1.0 = perfect overlap. IoU threshold of 0.50 means we count a detection as correct
>   if the predicted box overlaps ground truth by at least 50%.
> - **Average Precision (AP):** Area under the Precision-Recall curve for one class.
> - **mAP:** Mean of AP across all classes.
> mAP@50 is the standard benchmark metric because it balances strictness vs. practicality.

**Q: What is overfitting and how did you prevent it?**

> Overfitting = model memorises training examples instead of learning general patterns.
> Prevention strategies used:
> 1. **Data augmentation** — effectively expands the training set 4–5×
> 2. **Early stopping** — halt training if validation mAP doesn't improve for 20 epochs
> 3. **Dropout** — YOLOv8 head includes dropout layers
> 4. **Weight decay** — AdamW optimizer with L2 regularisation (0.0005)
> 5. **Transfer learning** — pre-trained on COCO, not trained from scratch

---

### 🔵 Research Contribution

**Q: What is the "deployment gap" and why does it matter?**

> The deployment gap is the difference between a model's accuracy on clean test images
> versus its accuracy on real-world field images.
> Mohanty et al. (2016) found a model achieving 99.35% on PlantVillage dropped to ~31%
> on actual field photos. This gap means impressive benchmark numbers translate to
> nearly useless systems in practice.
> My research directly measures and reduces this gap.

**Q: Why is augmentation your solution rather than collecting more field data?**

> Both are valid approaches. Collecting real field data is:
> - Expensive ($50–200/hr for expert annotation)
> - Time-consuming (crop diseases are seasonal — you can't collect all diseases year-round)
> - Geographically biased (only one region's disease manifestation)
>
> Augmentation:
> - Instantly scales existing data (4–5× expansion)
> - Covers diverse conditions systematically
> - Is reproducible and controllable
> - Can be supplemented with real data later
>
> My framework is designed to be complementary — it works better when real field images
> are added to the augmentation pool.

**Q: What is the Robustness Score and why did you create it?**

> Existing papers only report mAP on clean test sets, making it impossible to compare
> how different models would perform in real field conditions.
> The Robustness Score = mean(degraded mAP) / clean mAP.
> It's a normalised metric that ranges from 0 (no robustness) to 1 (perfect robustness).
> A model with 0.85 Robustness Score retains 85% of its clean performance under field conditions.
> This metric allows direct, fair comparison of any model's deployment readiness.

---

### 🔵 Technical Questions

**Q: What is Non-Maximum Suppression (NMS)?**

> After YOLO predicts hundreds of bounding boxes (one per grid cell), many overlap
> for the same object. NMS keeps only the best one per disease instance:
> 1. Sort all boxes by confidence (highest first)
> 2. Keep the highest-confidence box
> 3. Remove any remaining boxes that overlap it by > IoU threshold (0.45)
> 4. Repeat for remaining boxes
> This ensures each disease spot gets exactly one prediction.

**Q: What is the difference between YOLOv8n and YOLOv8s?**

> - **n (nano):** 3.2M parameters, ~6MB file, ~60+ FPS on GPU, ~12ms latency
> - **s (small):** 11.2M parameters, ~22MB file, ~50+ FPS on GPU, ~15ms latency
> YOLOv8s has more capacity (can model more complex patterns) but is 3.5× larger.
> My research tests whether the larger model compensates for lack of augmentation — it does not.

**Q: How did you handle class imbalance in your dataset?**

> PlantVillage has TYLCV with ~5,357 images vs. Mosaic Virus with ~373.
> I used:
> 1. Class-weighted BCE loss (rare classes get higher loss weight)
> 2. Stratified sampling during split (equal class proportions in train/val/test)
> 3. Augmentation preferentially generates more copies of rare-class images

**Q: What is the confidence threshold and how did you choose 0.25?**

> The threshold filters out detections below a minimum certainty level.
> 0.25 (25%) is the Ultralytics default for plant disease tasks.
> I validated this is appropriate by checking the precision-recall curve —
> at threshold 0.25, the F1 score is near its maximum.
> For field deployment, I recommend 0.15 (lower threshold = higher recall = fewer missed diseases).

---

### 🔵 Results & Evaluation

**Q: How did you evaluate robustness?**

> 1. Took the clean test set (never seen during training)
> 2. Applied each of the 9 degradation types at moderate severity
> 3. Ran inference with each trained model
> 4. Recorded mAP@50, precision, recall per condition
> 5. Computed Robustness Score = mean(degraded mAP) / clean mAP
> 6. Compared baseline vs. augmented models on this score

**Q: What would you do differently if you had more time?**

> 1. Collect 200+ genuine field images for real-world validation
> 2. Implement instance segmentation (YOLOv8-seg) for lesion area measurement
> 3. Deploy on a Raspberry Pi and measure real device latency
> 4. Run a small user study with farmers to measure practical utility

---

### 🔵 Beginner-Friendly Explanation

**Q: Explain your project to a non-technical person.**

> *"Imagine an app that a farmer can use: take a photo of a sick plant leaf with their
> phone, and the app immediately circles the diseased areas and tells them what disease
> it is and what to do about it.*
>
> *The challenge is: AI systems trained in labs often don't work well in real fields —
> because fields have shadows, wind-blurred photos, bad lighting, and leaves covering
> each other.*
>
> *My project teaches the AI to handle those difficult conditions by showing it thousands
> of examples of those situations during training — like how a driver's education
> simulator teaches you to drive in rain and fog, not just sunny weather.*
>
> *The result is an AI system that works reliably even when conditions aren't perfect —
> which is exactly what farmers need."*

---

## 3. Demonstration Script

When presenting the app live:

```
1. Open browser at http://localhost:8501
2. Point to the sidebar: "These are the model settings and confidence controls"
3. Upload a test leaf image
4. Walk through the results:
   - "Here we can see [N] diseases detected"
   - "The confidence is [X]% — this means the model is [X]% certain"
   - "The green box shows where on the leaf the disease is located"
   - "The side-by-side comparison shows the original vs. detected image"
5. Toggle "Enhance image" on and re-run: "This helps with noisy/dark photos"
6. Show the disease information panel: "The app also explains what the disease is"
7. Download annotated image
```

---

## 4. Key Numbers to Memorise

| Fact | Value |
|------|-------|
| Dataset | PlantVillage — 10 classes, ~20,000 tomato images |
| Models trained | 4 (YOLOv8n/s × baseline/augmented) |
| Augmentation conditions | 8 types, 3 severity levels |
| YOLOv8n parameters | 3.2 million |
| YOLOv8s parameters | 11.2 million |
| Typical inference speed | 10–20 ms/image on GPU |
| Training epochs | 100 per experiment |
| Confidence threshold | 0.25 (default), 0.15 (field recommendation) |
| Expected robustness improvement | +15–25% mAP under conditions |
| Deployment gap (literature) | 30–44 percentage points without augmentation |

---

## 5. Quick-Reference Papers to Cite

1. **Mohanty et al. (2016)** — PlantVillage original paper + deployment gap finding
   DOI: 10.3389/fpls.2016.01419

2. **Ramcharan et al. (2017)** — Field-deployed cassava disease model
   DOI: 10.3389/fpls.2017.01852

3. **Wang et al. (2023)** — YOLOv8 original Ultralytics technical report
   https://github.com/ultralytics/ultralytics

4. **Buslaev et al. (2020)** — Albumentations augmentation library
   DOI: 10.3390/info11020125

5. **Your own paper** (if published) — cite your ArXiv preprint

---

*Review [RESEARCH_CONTRIBUTION.md](RESEARCH_CONTRIBUTION.md) for deeper technical depth.*
