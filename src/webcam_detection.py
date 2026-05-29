"""
webcam_detection.py
─────────────────────────────────────────────────────────────
Real-time plant disease detection from webcam or video file.

Features:
  • Live bounding box overlay at real-time frame rate
  • FPS counter and inference time display
  • Press 's' to save current frame + detections
  • Press 'q' to quit
  • Works with: webcam, USB camera, IP camera, video file

Usage
─────
  # Webcam (device index 0)
  python src/webcam_detection.py --model models/weights/best.pt

  # Different webcam
  python src/webcam_detection.py --model best.pt --source 1

  # Video file
  python src/webcam_detection.py --model best.pt --source field_video.mp4

  # Lower resolution for faster inference on CPU
  python src/webcam_detection.py --model best.pt --width 480 --height 360

  # Save output video
  python src/webcam_detection.py --model best.pt --save-video

Note: Requires a display. For headless servers, use image_predict.py instead.

Author  : Your Name
Project : Plant Disease YOLOv8
"""

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
from inference import PlantDiseaseDetector


def overlay_stats(
    frame,
    fps: float,
    inference_ms: float,
    n_det: int,
    device: str,
) -> None:
    """Draw FPS, inference time, and detection count on frame corner."""
    h, w = frame.shape[:2]
    # Semi-transparent stats bar
    bar = frame[0:80, 0:300].copy()
    cv2.rectangle(frame, (0, 0), (300, 80), (20, 20, 20), -1)
    cv2.addWeighted(frame[0:80, 0:300], 0.4, bar, 0.6, 0, frame[0:80, 0:300])

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"FPS: {fps:.1f}", (8, 22),
                font, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Inference: {inference_ms:.0f} ms", (8, 44),
                font, 0.6, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Detections: {n_det}  [{device}]", (8, 66),
                font, 0.5, (180, 180, 180), 1, cv2.LINE_AA)


def run_webcam(
    model_path:  str,
    source:      str = "0",
    conf:        float = 0.25,
    iou:         float = 0.45,
    width:       int   = 640,
    height:      int   = 480,
    device:      str   = "",
    save_video:  bool  = False,
    output_dir:  str   = "app/outputs",
) -> None:
    """
    Run real-time detection loop.

    Frame pipeline per iteration:
      1. Read frame from VideoCapture
      2. Pass to detector.predict()  (YOLOv8 inference)
      3. Draw bounding boxes with annotate_image()
      4. Overlay FPS + stats
      5. Display with cv2.imshow()
      6. Handle keyboard shortcuts
    """
    detector = PlantDiseaseDetector(
        weights = model_path,
        conf    = conf,
        iou     = iou,
        device  = device,
    )
    logger.info(f"Detector ready | device={detector.device}")

    # Open camera / video
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        logger.error(f"Cannot open source: {source}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Optional video writer
    writer = None
    if save_video:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts  = int(time.time())
        vp  = out_dir / f"detection_{ts}.avi"
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(str(vp), fourcc, 20, (width, height))
        logger.info(f"Saving video → {vp}")

    # FPS tracking (rolling window of 30 frames)
    fps_window  = deque(maxlen=30)
    frame_count = 0
    saved_count = 0
    last_t      = time.perf_counter()
    last_ms     = 0.0
    last_ndet   = 0

    logger.info("Press 's' to save frame | 'q' to quit | 'p' to pause")

    paused = False
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                logger.info("Stream ended or camera disconnected.")
                break

            # ── Inference ─────────────────────────────────────
            result      = detector.predict(frame)
            last_ms     = result.inference_ms
            last_ndet   = result.n_detections
            annotated   = result.annotated_image or frame

            # ── FPS ───────────────────────────────────────────
            now = time.perf_counter()
            fps_window.append(1.0 / max(now - last_t, 1e-6))
            last_t = now
            fps    = sum(fps_window) / len(fps_window)
            frame_count += 1

            overlay_stats(annotated, fps, last_ms, last_ndet, detector.device)
            display = annotated

            if writer:
                writer.write(cv2.resize(display, (width, height)))

        # ── Show ──────────────────────────────────────────────
        cv2.imshow("Plant Disease Detection — YOLOv8", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            logger.info("Quit by user.")
            break

        elif key == ord("s"):
            saved_count += 1
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            fname = out_dir / f"capture_{int(time.time())}_{saved_count}.jpg"
            cv2.imwrite(str(fname), display, [cv2.IMWRITE_JPEG_QUALITY, 95])
            logger.info(f"Saved → {fname}")

        elif key == ord("p"):
            paused = not paused
            logger.info("Paused." if paused else "Resumed.")

    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    logger.success(f"Processed {frame_count} frames | {saved_count} saved.")


# ════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Real-time plant disease detection from webcam or video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",      type=str, required=True)
    p.add_argument("--source",     type=str, default="0",
                   help="Camera index (0,1,2) or video file path")
    p.add_argument("--conf",       type=float, default=0.25)
    p.add_argument("--iou",        type=float, default=0.45)
    p.add_argument("--width",      type=int,   default=640)
    p.add_argument("--height",     type=int,   default=480)
    p.add_argument("--device",     type=str,   default="")
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--output",     type=str,   default="app/outputs")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_webcam(
        model_path = args.model,
        source     = args.source,
        conf       = args.conf,
        iou        = args.iou,
        width      = args.width,
        height     = args.height,
        device     = args.device,
        save_video = args.save_video,
        output_dir = args.output,
    )
