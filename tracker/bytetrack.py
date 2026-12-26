"""ByteTrack baseline tracking using pretrained YOLO26n and Ultralytics ByteTrack.

Matches the Colab baseline configuration with consistent conf=0.01 (Cells 14 & 16 /
baseline_visual), imgsz=640, and standard bytetrack.yaml defaults.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import cv2
import torch
from ultralytics import YOLO

from utils.video_processor import (
    DEFAULT_FALLBACK_FPS,
    create_video_writer,
    open_video_capture,
)

MODEL_PATH = "yolo26n.pt"
TRACKER_CONFIG = "bytetrack.yaml"
DETECTION_CONFIDENCE = 0.01
IMAGE_SIZE = 640

ProgressCallback = Callable[[int, int, dict[str, Any]], None]


def get_inference_device() -> tuple[int | str, str]:
    """Select GPU device 0 when CUDA is available, otherwise CPU."""
    if torch.cuda.is_available():
        return 0, f"CUDA ({torch.cuda.get_device_name(0)})"
    return "cpu", "CPU"


def run_bytetrack_baseline(
    video_path: str | Path,
    output_path: str | Path,
    model_path: str = MODEL_PATH,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run pretrained YOLO26n + standard ByteTrack baseline on a video file.

    Does not train or fine-tune the detector.
    Writes the original annotated video using the mp4v codec.
    """
    device, device_label = get_inference_device()
    model = YOLO(model_path)

    cap = open_video_capture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    estimated_total_frames = int(max(0, cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Could not read valid frame dimensions from video.")

    fps_is_fallback = fps <= 0
    if fps_is_fallback:
        fps = DEFAULT_FALLBACK_FPS

    writer = create_video_writer(output_path, fps, width, height)

    total_frames = 0
    total_detections = 0
    all_track_ids: set[int] = set()
    detections_per_frame: list[int] = []

    start_time = time.perf_counter()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            total_frames += 1

            results = model.track(
                frame,
                persist=True,
                tracker=TRACKER_CONFIG,
                imgsz=IMAGE_SIZE,
                conf=DETECTION_CONFIDENCE,
                device=device,
                verbose=False,
            )

            result = results[0]
            boxes = result.boxes

            frame_detections = 0
            if boxes is not None and len(boxes) > 0:
                frame_detections = len(boxes)
                total_detections += frame_detections

                if boxes.id is not None:
                    ids = boxes.id.cpu().numpy().astype(int)
                    all_track_ids.update(ids.tolist())

            detections_per_frame.append(frame_detections)

            annotated_frame = result.plot()
            writer.write(annotated_frame)

            if progress_callback is not None:
                progress_callback(
                    total_frames,
                    estimated_total_frames,
                    {
                        "detections": frame_detections,
                        "unique_ids": len(all_track_ids),
                    },
                )
    finally:
        cap.release()
        writer.release()

    processing_time = time.perf_counter() - start_time

    if total_frames == 0:
        raise ValueError("No readable frames were found in the uploaded video.")

    processing_fps = total_frames / processing_time if processing_time > 0 else 0.0
    avg_detections = total_detections / max(total_frames, 1)

    return {
        "mode": "ByteTrack Baseline",
        "model_path": model_path,
        "tracker_config": TRACKER_CONFIG,
        "detection_confidence": DETECTION_CONFIDENCE,
        "image_size": IMAGE_SIZE,
        "device": device_label,
        "output_video_path": str(output_path),
        "frames_processed": total_frames,
        "estimated_header_frames": estimated_total_frames,
        "width": width,
        "height": height,
        "resolution": f"{width} x {height}",
        "input_fps": round(fps, 2),
        "fps_is_fallback": fps_is_fallback,
        "total_detections": total_detections,
        "average_detections_per_frame": round(avg_detections, 2),
        "unique_bytetrack_ids": len(all_track_ids),
        "memory_ids_created": None,
        "recovery_events": [],
        "recovery_count": None,
        "active_tracks_end": None,
        "lost_tracks_end": None,
        "internal_collisions": [],
        "independent_collisions": [],
        "historical_aliases": {},
        "avg_recovery_score": None,
        "min_recovery_score": None,
        "max_recovery_score": None,
        "processing_time": round(processing_time, 2),
        "processing_fps": round(processing_fps, 2),
        "detections_per_frame": detections_per_frame,
        "active_tracks_per_frame": None,
        "lost_tracks_per_frame": None,
    }
