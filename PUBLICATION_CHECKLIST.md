# ✅ Publication Checklist

**Project:** Enhancing YOLOv8 Plant Disease Detection Under Real-World Agricultural Conditions

---

## Phase 1 — Code & Data ✅

- [ ] All Python scripts run without errors
- [ ] `requirements.txt` is complete and pinned
- [ ] `dataset.yaml` paths are correct (relative, not absolute)
- [ ] `src/config.py` experiment registry matches actual experiment names
- [ ] All 4 experiments trained (`train.py --all`)
- [ ] `verify_dataset.py` passes with 0 errors
- [ ] `split_dataset.py` ensures no data leakage between splits
- [ ] `.gitignore` excludes: `venv/`, `datasets/`, `*.pt`, `__pycache__/`

---

## Phase 2 — Experiments ✅

- [ ] YOLOv8n Baseline — training complete
- [ ] YOLOv8n Augmented — training complete
- [ ] YOLOv8s Baseline — training complete
- [ ] YOLOv8s Augmented — training complete
- [ ] All 4 models evaluated on test set (`evaluate.py --compare-all`)
- [ ] Robustness testing run for all experiments (`robustness_testing.py`)
- [ ] Speed benchmarks recorded (`benchmark.py --all`)
- [ ] `results/evaluation_summary.csv` is populated
- [ ] Experiment checkpoints saved to `experiments/*/weights/best.pt`

---

## Phase 3 — Results & Figures ✅

- [ ] `python scripts/finalize_project.py` runs successfully
- [ ] mAP@50 comparison bar chart generated (300 DPI)
- [ ] Robustness heatmap generated (300 DPI)
- [ ] Radar chart generated (300 DPI)
- [ ] Speed-accuracy scatter plot generated (300 DPI)
- [ ] Training curves saved for each experiment
- [ ] Confusion matrices saved for each experiment
- [ ] Sample prediction images saved (clean + degraded)
- [ ] All figures reviewed for correct labels, titles, font sizes

---

## Phase 4 — Paper / Report ✅

- [ ] Abstract written (≤ 250 words)
- [ ] Introduction with motivation and problem statement
- [ ] Related work section (≥ 10 citations)
- [ ] Methodology section with augmentation details
- [ ] Experimental setup (hardware, hyperparameters, dataset stats)
- [ ] Results section with all tables filled
- [ ] Discussion section addressing RQ1–RQ4
- [ ] Limitations section (`LIMITATIONS.md` content)
- [ ] Conclusion with contributions summary
- [ ] Future work (`FUTURE_IMPROVEMENTS.md` content)
- [ ] References in IEEE format
- [ ] `python scripts/generate_report.py --latex` — LaTeX tables generated
- [ ] All figure captions written (see `paper/EVALUATION_REPORT.md`)
- [ ] Paper formatted to IEEE template (double-column, 10pt)
- [ ] Spell-check and grammar review complete
- [ ] Paper under page limit (IEEE Access: no limit; CVPR: 8 pages)

---

## Phase 5 — GitHub Repository ✅

- [ ] Repository initialised: `git init`
- [ ] `.gitignore` added and committed
- [ ] README.md reviewed and badges working
- [ ] All source files committed
- [ ] Documentation files committed (`docs/`)
- [ ] `paper/EVALUATION_REPORT.md` committed
- [ ] `RESEARCH_CONTRIBUTION.md` committed
- [ ] `LIMITATIONS.md` committed
- [ ] `FUTURE_IMPROVEMENTS.md` committed
- [ ] `VIVA_PREPARATION.md` committed
- [ ] This checklist committed
- [ ] Initial commit tagged: `git tag v1.0-submission`
- [ ] Repository pushed to GitHub

```bash
git init
git add .
git commit -m "Initial research project submission"
git tag v1.0-submission
git remote add origin https://github.com/yourusername/plant-disease-yolov8.git
git push -u origin main --tags
```

---

## Phase 6 — Model Release ✅

- [ ] Best model exported to ONNX (`scripts/finalize_project.py`)
- [ ] Model card written (see template below)
- [ ] Model uploaded to Hugging Face Hub (optional)
- [ ] Model licence stated (MIT / CC BY 4.0)
- [ ] Inference demo notebook published (Colab link in README)

### Model Card Template

```yaml
# model-card.yaml
model_name: yolov8n_augmented_plant_disease
task: object-detection
license: mit
language: en
datasets:
  - plantvillage
metrics:
  - mAP50: FILL
  - mAP50_95: FILL
tags:
  - yolov8
  - plant-disease
  - agriculture
  - computer-vision
framework: pytorch
```

---

## Phase 7 — Submission Preparation ✅

- [ ] PDF export of paper reviewed (fonts embedded, images clear)
- [ ] Supplementary material prepared (code link, dataset instructions)
- [ ] Cover letter written (if required)
- [ ] Author information complete
- [ ] Keywords selected (5–7, IEEE format)
- [ ] Submission portal account created
- [ ] Conflict of interest declaration prepared
- [ ] Ethics statement (if required by venue)

### Recommended Venues

| Venue | Type | Deadline (typical) | Impact |
|-------|------|-------------------|--------|
| IEEE Access | Journal | Rolling | Q1, open access |
| Computers and Electronics in Agriculture | Journal | Rolling | Q1 |
| Pattern Recognition Letters | Journal | Rolling | Q2 |
| CVPR Workshop (AgriVision) | Conference | Jan/Feb | Prestigious |
| ICIP | Conference | Feb | Good for CV work |
| IJCAI Workshop | Conference | Jan | Broad AI |

---

## Phase 8 — Demo / Presentation ✅

- [ ] Streamlit app tested on clean images
- [ ] Streamlit app tested on dark/noisy images (with preprocessing)
- [ ] Demo images prepared (5–10 diverse examples)
- [ ] Webcam detection tested (if hardware available)
- [ ] Presentation slides created (max 15 slides for 15-min talk)
- [ ] `VIVA_PREPARATION.md` reviewed and key answers memorised
- [ ] Live demo rehearsed (2 full runs minimum)
- [ ] Backup: screenshots of app ready in case live demo fails

---

## Quick Commands — Final Check

```bash
# Verify everything works end-to-end
cd "reserch project"
source venv/bin/activate

# 1. Verify dataset
python src/verify_dataset.py

# 2. Train (if not done)
python src/train.py --all --epochs 100

# 3. Evaluate
python src/evaluate.py --compare-all

# 4. Robustness
python src/robustness_testing.py --compare yolov8n_baseline yolov8n_augmented

# 5. Finalize (generates figures + FINAL_RESULTS.md + archive)
python scripts/finalize_project.py --skip-zip

# 6. Generate report
python scripts/generate_report.py --latex

# 7. Launch app for demo
streamlit run app/app.py
```

---

*Complete by: _____________ | Submitted by: _____________*
