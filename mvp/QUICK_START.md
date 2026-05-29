# ⚡ MVP Quick Start Guide

Follow these steps to run the minimal plant disease YOLOv8 prototype.

---

## ⚡ The 1-Command Verification

To run the entire pipeline (setup dataset, verify, train 2 epochs, and run predictions) in one go to make sure everything works perfectly on your system:

```bash
cd "/Users/subhanshusingh/reserch project"
source venv/bin/activate
python mvp/test_pipeline.py
```

---

## 🛠️ Step-by-Step Execution

### 1. Build the Dataset
Generate 50 images per class (100 total) to train a working prototype:
```bash
python mvp/setup_dataset.py --train-n 40 --val-n 5 --test-n 5
```

### 2. Verify Annotations
```bash
python mvp/dataset_check.py
```
Open `mvp/outputs/annotations_preview.jpg` to make sure bounding boxes align perfectly with simulated disease lesions.

### 3. Fine-Tune YOLOv8s
```bash
python mvp/train.py --epochs 50 --batch 8
```
*Note: If you have an Apple Silicon Mac (M1/M2/M3/M4) or a GPU, YOLOv8 will automatically run accelerated. If running on CPU, 50 epochs on 100 images will take around 5–10 minutes.*

### 4. Run Inference on Test Images
```bash
python mvp/predict.py
```
Check `mvp/outputs/` to review predictions. Bounding boxes are automatically color-coded:
*   **Green:** Healthy
*   **Brown/Orange:** Early_Blight

---

## 📈 Monitoring Model Learning

### How to verify the model is actually learning:
1. **Loss Curves:** Check `mvp/runs/plant_disease_mvp/results.png`.
   - `train/box_loss` and `train/cls_loss` should decline smoothly.
   - `val/box_loss` and `val/cls_loss` should also decrease. If validation losses rise while training losses decline, your model is **overfitting**.
2. **mAP Metrics:**
   - In your console logs, look at the `metrics/mAP50(B)` and `metrics/mAP50-95(B)` column.
   - A healthy training run on our 2-class MVP dataset will reach **mAP50 > 0.85** by epoch 30.

### Detecting Underfitting:
- If `box_loss` or `cls_loss` remains high and flat.
- If `mAP50` fluctuates below `0.50` on validation split.
- **Fix:** Increase the training duration (`--epochs 100`), or fine-tune from a larger backbone model (e.g., `yolov8m.pt`).

---

## 🎯 How to Scale Up to the Full Research System

Once this MVP executes successfully, you can scale to the full project:
1. **More Classes:** Modify `configs/dataset.yaml` to include all 10 classes.
2. **Robustness Augmentations:** Run the full Albumentations pipeline inside `src/augment.py` to test performance under degraded light, motion blur, shadows, and occlusion.
3. **Run Experiments:** Use `src/train.py` and `src/evaluate.py` to compare clean vs. augmented dataset models.
