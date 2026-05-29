# 🔍 MVP Debug Checklist & Troubleshooting

Use this checklist if your model predicts the same output for every image, or if training performance is poor.

---

## 🚨 The "Same Prediction" Troubleshooting Flow

If the model predicts "Healthy" (or "Early_Blight") for every single test image:

### 1. Check Label Distribution
**Problem:** All annotations in your dataset are assigned to Class 0 due to an off-by-one conversion error or wrong label mapping.
- **Run:** `python mvp/dataset_check.py`
- **Verify:** Look at the class counts printed in the console. If the number of Class 1 instances is `0` or near `0`, your labels are incorrect.
- **Fix:** Re-run `python mvp/setup_dataset.py` with `--synthetic-only` to generate a fresh, mathematically balanced dataset.

### 2. Verify Weights Loaded in Inference
**Problem:** The inference pipeline is loading the generic COCO pretrained model (`yolov8s.pt`) instead of your fine-tuned weights.
- **Verify:** The generic model does not know about plant diseases. It will either fail or predict unrelated labels.
- **Fix:** Run the prediction script using the explicit weights parameter pointing to your output folder:
  ```bash
  python mvp/predict.py --weights mvp/runs/plant_disease_mvp/weights/best.pt
  ```

---

## 📋 General Troubleshooting Checklist

### 1. Annotation Formats
*   [ ] Each `.txt` file contains values normalised to the `[0.0, 1.0]` range.
*   [ ] Coordinates are in `<class_id> <x_center> <y_center> <width> <height>` format.
*   [ ] Check for coordinate values outside the 0–1 range.

### 2. Dataset Split Leakage
*   [ ] Make sure no images in `train/` exist in `val/` or `test/`.
*   [ ] `dataset_check.py` automatically checks for split duplicate leakage.

### 3. Missing Labels
*   [ ] Run `python mvp/dataset_check.py` to confirm that all images have a matching label file.
*   [ ] Any image without a matching label file will be treated as background, which reduces detection sensitivity.

---

## 📈 Improving Accuracy Step-by-Step

| Step | Technique | Goal |
|------|-----------|------|
| **1** | Fine-tune from `yolov8s.pt` | Leverage features learned from COCO dataset (transfer learning) |
| **2** | Increase resolution to `--imgsz 640` | Allows model to detect small lesions and yellow halos |
| **3** | Train for `--epochs 50` or higher | Gives the optimizer enough steps to stabilize loss curves |
| **4** | Moderate augmentations | Prevent overfitting by adding horizontal flips and slight translation |
| **5** | Clean up raw datasets | Remove blurry, mislabeled, or out-of-focus background images |
