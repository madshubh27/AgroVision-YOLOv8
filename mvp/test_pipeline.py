"""
test_pipeline.py  ·  MVP Integration Test
═══════════════════════════════════════════════════════════════
Executes the entire MVP plant disease pipeline end-to-end to verify
it works flawlessly on your system.

Steps Executed:
  1. Dataset Setup       : Generates a tiny synthetic dataset (2 classes, 15 images)
  2. Dataset Validation  : Validates folder structure and annotations
  3. Model Fine-Tuning   : Trains YOLOv8s for 2 epochs (short run sanity-check)
  4. Model Inference     : Runs inference on test images and generates visualizations

Usage
─────
  python mvp/test_pipeline.py
"""

import subprocess
import sys
from pathlib import Path

# MVP path setup
MVP = Path(__file__).resolve().parent

# ANSI colors
GRN = "\033[92m"; YEL = "\033[93m"; RED = "\033[91m"; BOLD = "\033[1m"; RST = "\033[0m"


def run_command(cmd_list, description):
    """Utility to run commands and print colored progress."""
    print(f"\n{BOLD}[TEST STEP] {description}...{RST}")
    print(f"Executing: {' '.join(cmd_list)}")

    result = subprocess.run(cmd_list, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"{GRN}✓ Step Succeeded.{RST}")
        # Print a snippet of standard output if present
        if result.stdout:
            lines = result.stdout.strip().split("\n")
            print("\n".join(f"  | {line}" for line in lines[-5:]))
        return True
    else:
        print(f"{RED}✗ Step Failed with code {result.returncode}.{RST}")
        print("\nStandard Error Output:")
        print(result.stderr)
        return False


def main():
    print(f"\n{BOLD}{'═'*60}{RST}")
    print(f"{BOLD}  YOLOv8 Plant Disease MVP End-to-End Integration Test  {RST}")
    print(f"{BOLD}{'═'*60}{RST}\n")

    python_executable = sys.executable

    # Step 1: Generate small subset for quick test
    step1_cmd = [python_executable, str(MVP / "setup_dataset.py"), "--train-n", "10", "--val-n", "3", "--test-n", "2"]
    if not run_command(step1_cmd, "1. Setting up dataset (synthetic)"):
        sys.exit(1)

    # Step 2: Validate dataset integrity
    step2_cmd = [python_executable, str(MVP / "dataset_check.py")]
    if not run_command(step2_cmd, "2. Running annotation and dataset verification"):
        sys.exit(1)

    # Step 3: Run quick training run (2 epochs)
    step3_cmd = [python_executable, str(MVP / "train.py"), "--epochs", "2", "--batch", "4"]
    if not run_command(step3_cmd, "3. Starting 2-epoch fine-tuning run"):
        sys.exit(1)

    # Step 4: Run inference with generated weights
    best_pt = MVP / "runs" / "plant_disease_mvp" / "weights" / "best.pt"
    step4_cmd = [python_executable, str(MVP / "predict.py"), "--weights", str(best_pt)]
    if not run_command(step4_cmd, "4. Running model inference on test images"):
        sys.exit(1)

    print(f"\n{BOLD}{'═'*60}{RST}")
    print(f"{GRN}{BOLD}🎉 Success! The entire MVP pipeline works end-to-end.{RST}")
    print(f"  - Dataset generated, verified, trained, and predicted successfully.")
    print(f"  - Clean annotated outputs saved in: {MVP / 'outputs'}")
    print(f"  - Bounding box preview saved in: {MVP / 'outputs' / 'annotations_preview.jpg'}")
    print(f"{BOLD}{'═'*60}{RST}\n")


if __name__ == "__main__":
    main()
