"""Category-Aware Adaptive Track Memory for Real-Time Multi-Object Tracking.

Preserves the exact tested Colab implementation from Cell 41 (In[43]):
- Pretrained YOLO26n (no training or fine-tuning)
- Standard Ultralytics ByteTrack (bytetrack.yaml)
- Detection confidence: 0.01
- Max missing frames: 45
- Max motion history length: 30
- Recovery threshold: 0.72
- HSV (H, S) 16x16 L1-normalized histogram + correlation similarity
- Two-point constant-velocity linear motion prediction
- Recovery score: 0.5 * motion_score + 0.4 * appearance_score + 0.1 * time_score
- Global Hungarian assignment (scipy.optimize.linear_sum_assignment) with 1e6 invalid cost
- Strict one-memory-ID-per-frame collision prevention and alias retirement
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from utils.video_processor import (
    DEFAULT_FALLBACK_FPS,
    create_video_writer,
    open_video_capture,
)

# ================================================================
# 1. CONFIGURATION (Exact values from Cell 41 / In[43])
# ================================================================

MODEL_PATH = "yolo26n.pt"
TRACKER_CONFIG = "bytetrack.yaml"

DETECTION_CONFIDENCE = 0.01
MAX_MISSING_FRAMES = 45
MAX_HISTORY = 30
RECOVERY_THRESHOLD = 0.72

WEIGHT_MOTION = 0.5
WEIGHT_APPEARANCE = 0.4
WEIGHT_TIME = 0.1

INVALID_ASSIGNMENT_COST = 1e6

ProgressCallback = Callable[[int, int, dict[str, Any]], None]


# ================================================================
# 2. FEATURE EXTRACTION
# ================================================================

def center_of(box: list[float] | tuple[float, float, float, float]) -> tuple[float, float]:
    """Compute bounding box center (cx, cy)."""
    x1, y1, x2, y2 = box
    return (
        (x1 + x2) / 2,
        (y1 + y2) / 2,
    )


def appearance_feature(
    frame: np.ndarray,
    box: list[float] | tuple[float, float, float, float],
) -> np.ndarray | None:
    """Compute 16x16 L1-normalized H-S HSV histogram for a detection crop."""
    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [16, 16],
        [0, 180, 0, 256],
    )

    cv2.normalize(
        hist,
        hist,
        alpha=1,
        norm_type=cv2.NORM_L1,
    )

    return hist


def appearance_similarity(
    hist1: np.ndarray | None,
    hist2: np.ndarray | None,
) -> float:
    """Compare two HSV histograms using rescaled correlation similarity in [0, 1]."""
    if hist1 is None or hist2 is None:
        return 0.5

    correlation = cv2.compareHist(
        hist1,
        hist2,
        cv2.HISTCMP_CORREL,
    )

    return float(np.clip((correlation + 1) / 2, 0, 1))


# ================================================================
# 3. MOTION PREDICTION
# ================================================================

def predict_position(
    track: dict[str, Any],
    current_frame: int,
) -> tuple[float, float]:
    """Predict center position using constant velocity over the last two history points."""
    history = track["history"]

    if len(history) < 2:
        return track["center"]

    previous_frame, previous_x, previous_y = history[-1]
    first_frame, first_x, first_y = history[-2]

    elapsed = previous_frame - first_frame
    if elapsed <= 0:
        return track["center"]

    velocity_x = (previous_x - first_x) / elapsed
    velocity_y = (previous_y - first_y) / elapsed

    gap = current_frame - previous_frame

    predicted_x = previous_x + velocity_x * gap
    predicted_y = previous_y + velocity_y * gap

    return predicted_x, predicted_y


# ================================================================
# 4. ADAPTIVE RECOVERY SCORE (Exact formula from Cell 41 / In[43])
# ================================================================

def recovery_score(
    track: dict[str, Any],
    detection: dict[str, Any],
    frame_number: int,
    max_missing_frames: int = MAX_MISSING_FRAMES,
) -> float:
    """Compute category-aware adaptive recovery score in [0, 1]."""
    # Category compatibility
    if track["class"] != detection["class"]:
        return 0.0

    missing_frames = frame_number - track["last_seen"]
    if missing_frames <= 0:
        return 0.0

    if missing_frames > max_missing_frames:
        return 0.0

    # Predict object location
    predicted = predict_position(track, frame_number)

    distance = math.dist(predicted, detection["center"])
    max_distance = 50 + missing_frames * 8

    if distance > max_distance:
        return 0.0

    motion_score = 1 - distance / max_distance

    # Compare appearance
    appearance_score = appearance_similarity(
        track["appearance"],
        detection["appearance"],
    )

    # Penalize long disappearance
    time_score = 1 - missing_frames / max_missing_frames

    # Weighted recovery score (exact Cell 41 weights: 0.5 / 0.4 / 0.1)
    score = (
        WEIGHT_MOTION * motion_score
        + WEIGHT_APPEARANCE * appearance_score
        + WEIGHT_TIME * time_score
    )

    return float(np.clip(score, 0, 1))


# ================================================================
# 5. GLOBAL HUNGARIAN ASSIGNMENT
# ================================================================

def global_identity_assignment(
    detections: list[dict[str, Any]],
    available_lost_tracks: dict[int, dict[str, Any]],
    frame_number: int,
    recovery_threshold: float = RECOVERY_THRESHOLD,
    max_missing_frames: int = MAX_MISSING_FRAMES,
) -> list[dict[str, Any]]:
    """Solve global one-to-one recovery matching via Hungarian assignment."""
    if not detections or not available_lost_tracks:
        return []

    memory_ids = list(available_lost_tracks.keys())

    cost_matrix = np.full(
        (len(detections), len(memory_ids)),
        INVALID_ASSIGNMENT_COST,
        dtype=float,
    )

    for i, detection in enumerate(detections):
        for j, memory_id in enumerate(memory_ids):
            score = recovery_score(
                available_lost_tracks[memory_id],
                detection,
                frame_number,
                max_missing_frames=max_missing_frames,
            )

            if score >= recovery_threshold:
                cost_matrix[i, j] = 1 - score

    rows, cols = linear_sum_assignment(cost_matrix)

    matches: list[dict[str, Any]] = []
    for row, col in zip(rows, cols):
        if cost_matrix[row, col] < INVALID_ASSIGNMENT_COST:
            matches.append(
                {
                    "detection_index": int(row),
                    "memory_id": int(memory_ids[col]),
                    "score": float(1 - cost_matrix[row, col]),
                }
            )

    return matches


# ================================================================
# 6. MAIN TRACKING PIPELINE
# ================================================================

def get_inference_device() -> tuple[int | str, str]:
    """Select GPU device 0 when CUDA is available, otherwise CPU."""
    if torch.cuda.is_available():
        return 0, f"CUDA ({torch.cuda.get_device_name(0)})"
    return "cpu", "CPU"


def run_adaptive_memory_tracking(
    video_path: str | Path,
    output_path: str | Path,
    model_path: str = MODEL_PATH,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run Category-Aware Adaptive Track Memory on a video file.

    Preserves the exact logic, formula, thresholds, and audits from Cell 41 (In[43]).
    Does not train or fine-tune YOLO26n.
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

    # Memory state (per-run, isolated from global state)
    active_tracks: dict[int, dict[str, Any]] = {}
    lost_tracks: dict[int, dict[str, Any]] = {}
    raw_to_memory_id: dict[int, int] = {}
    next_memory_id = 1

    total_detections = 0
    recovery_events: list[dict[str, Any]] = []
    collision_events: list[dict[str, Any]] = []

    seen_raw_ids: set[int] = set()
    frame_assignments: list[dict[str, Any]] = []

    # Passive per-frame counts for UI charts (does not alter tracking logic)
    detections_per_frame: list[int] = []
    active_tracks_per_frame: list[int] = []
    lost_tracks_per_frame: list[int] = []

    def create_memory_track(detection: dict[str, Any], frame_number: int) -> int:
        nonlocal next_memory_id
        memory_id = next_memory_id
        next_memory_id += 1

        center = detection["center"]
        track = {
            "class": detection["class"],
            "bbox": detection["bbox"],
            "center": center,
            "confidence": detection["confidence"],
            "appearance": detection["appearance"],
            "history": [(frame_number, center[0], center[1])],
            "last_seen": frame_number,
            "status": "active",
        }
        active_tracks[memory_id] = track
        return memory_id

    def update_memory_track(
        track: dict[str, Any],
        detection: dict[str, Any],
        frame_number: int,
    ) -> None:
        track["class"] = detection["class"]
        track["bbox"] = detection["bbox"]
        track["center"] = detection["center"]
        track["confidence"] = detection["confidence"]

        if detection["appearance"] is not None:
            track["appearance"] = detection["appearance"]

        center = detection["center"]
        track["history"].append((frame_number, center[0], center[1]))
        track["history"] = track["history"][-MAX_HISTORY:]
        track["last_seen"] = frame_number
        track["status"] = "active"

    def retire_old_aliases(memory_id: int) -> None:
        old_ids = [
            raw_id
            for raw_id, mapped_id in raw_to_memory_id.items()
            if mapped_id == memory_id
        ]
        for old_raw_id in old_ids:
            del raw_to_memory_id[old_raw_id]

    frame_number = 0
    start_time = time.perf_counter()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_number += 1
            active_at_start = set(active_tracks.keys())

            # YOLO26n + ByteTrack
            results = model.track(
                frame,
                persist=True,
                tracker=TRACKER_CONFIG,
                conf=DETECTION_CONFIDENCE,
                device=device,
                verbose=False,
            )

            boxes = results[0].boxes
            detections: list[dict[str, Any]] = []

            # --------------------------------------------------------
            # A. EXTRACT DETECTIONS
            # --------------------------------------------------------
            if boxes is not None and boxes.id is not None:
                raw_ids = boxes.id.cpu().numpy().astype(int)
                bboxes = boxes.xyxy.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()

                for i in range(len(raw_ids)):
                    box = bboxes[i].tolist()
                    detection = {
                        "raw_id": int(raw_ids[i]),
                        "class": model.names[int(classes[i])],
                        "bbox": box,
                        "center": center_of(box),
                        "confidence": float(confidences[i]),
                        "appearance": appearance_feature(frame, box),
                    }
                    detections.append(detection)

            total_detections += len(detections)
            detections_per_frame.append(len(detections))

            for detection in detections:
                seen_raw_ids.add(detection["raw_id"])

            # Process higher-confidence detections first
            detections.sort(
                key=lambda d: d["confidence"],
                reverse=True,
            )

            visible_memory_ids: set[int] = set()
            pending_detections: list[dict[str, Any]] = []

            # --------------------------------------------------------
            # B. RESOLVE KNOWN BYTETRACK IDS
            # --------------------------------------------------------
            for detection in detections:
                raw_id = detection["raw_id"]

                if raw_id not in raw_to_memory_id:
                    pending_detections.append(detection)
                    continue

                memory_id = raw_to_memory_id[raw_id]

                # Strict one-memory-ID-per-frame rule
                if memory_id in visible_memory_ids:
                    collision_events.append(
                        {
                            "frame": frame_number,
                            "memory_id": memory_id,
                            "raw_id": raw_id,
                        }
                    )
                    del raw_to_memory_id[raw_id]
                    pending_detections.append(detection)
                    continue

                # Reactivate lost identity if necessary
                if memory_id in lost_tracks:
                    active_tracks[memory_id] = lost_tracks.pop(memory_id)

                if memory_id not in active_tracks:
                    del raw_to_memory_id[raw_id]
                    pending_detections.append(detection)
                    continue

                update_memory_track(
                    active_tracks[memory_id],
                    detection,
                    frame_number,
                )
                visible_memory_ids.add(memory_id)

            # --------------------------------------------------------
            # C. GLOBAL RECOVERY OF LOST IDENTITIES
            # --------------------------------------------------------
            available_lost_tracks = {
                memory_id: track
                for memory_id, track in lost_tracks.items()
                if memory_id not in visible_memory_ids
            }

            matches = global_identity_assignment(
                pending_detections,
                available_lost_tracks,
                frame_number,
            )

            matched_detection_indices: set[int] = set()

            for match in matches:
                index = match["detection_index"]
                memory_id = match["memory_id"]
                detection = pending_detections[index]
                raw_id = detection["raw_id"]

                # Final collision safeguard
                if memory_id in visible_memory_ids:
                    continue

                # Retire old ByteTrack aliases
                retire_old_aliases(memory_id)

                # Recover previous memory
                track = lost_tracks.pop(memory_id)
                active_tracks[memory_id] = track

                update_memory_track(
                    active_tracks[memory_id],
                    detection,
                    frame_number,
                )

                raw_to_memory_id[raw_id] = memory_id
                visible_memory_ids.add(memory_id)
                matched_detection_indices.add(index)

                recovery_events.append(
                    {
                        "frame": frame_number,
                        "memory_id": memory_id,
                        "new_byte_track_id": raw_id,
                        "score": round(match["score"], 4),
                    }
                )

            # --------------------------------------------------------
            # D. CREATE NEW IDENTITIES
            # --------------------------------------------------------
            for index, detection in enumerate(pending_detections):
                if index in matched_detection_indices:
                    continue

                raw_id = detection["raw_id"]
                memory_id = create_memory_track(detection, frame_number)
                raw_to_memory_id[raw_id] = memory_id
                visible_memory_ids.add(memory_id)

            # --------------------------------------------------------
            # E. SAVE INDEPENDENT FRAME ASSIGNMENTS
            # --------------------------------------------------------
            current_frame_assignments: list[tuple[int, int]] = []
            for detection in detections:
                raw_id = detection["raw_id"]
                memory_id = raw_to_memory_id.get(raw_id)
                if memory_id is not None:
                    current_frame_assignments.append((raw_id, memory_id))

            frame_assignments.append(
                {
                    "frame": frame_number,
                    "assignments": current_frame_assignments,
                }
            )

            # --------------------------------------------------------
            # F. MOVE DISAPPEARED TRACKS TO LOST MEMORY
            # --------------------------------------------------------
            for memory_id in active_at_start:
                if memory_id not in visible_memory_ids:
                    if memory_id in active_tracks:
                        track = active_tracks.pop(memory_id)
                        track["status"] = "lost"
                        lost_tracks[memory_id] = track

            # --------------------------------------------------------
            # G. EXPIRE OLD LOST TRACKS
            # --------------------------------------------------------
            expired_ids = [
                memory_id
                for memory_id, track in lost_tracks.items()
                if (frame_number - track["last_seen"]) > MAX_MISSING_FRAMES
            ]
            for memory_id in expired_ids:
                del lost_tracks[memory_id]
                retire_old_aliases(memory_id)

            active_tracks_per_frame.append(len(active_tracks))
            lost_tracks_per_frame.append(len(lost_tracks))

            # --------------------------------------------------------
            # H. DRAW MEMORY ID ANNOTATIONS
            # --------------------------------------------------------
            for detection in detections:
                raw_id = detection["raw_id"]
                memory_id = raw_to_memory_id.get(raw_id)
                if memory_id is None:
                    continue

                x1, y1, x2, y2 = map(int, detection["bbox"])
                label = f"{detection['class']}  ID: {memory_id}"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

            writer.write(frame)

            if progress_callback is not None:
                progress_callback(
                    frame_number,
                    estimated_total_frames,
                    {
                        "active": len(active_tracks),
                        "lost": len(lost_tracks),
                        "recoveries": len(recovery_events),
                    },
                )
    finally:
        cap.release()
        writer.release()

    processing_time = time.perf_counter() - start_time

    if frame_number == 0:
        raise ValueError("No readable frames were found in the uploaded video.")

    processing_fps = frame_number / processing_time if processing_time > 0 else 0.0

    # ================================================================
    # INDEPENDENT COLLISION AUDIT
    # ================================================================
    independent_collisions: list[dict[str, Any]] = []
    for record in frame_assignments:
        memory_to_raw: dict[int, list[int]] = defaultdict(list)
        for raw_id, memory_id in record["assignments"]:
            memory_to_raw[memory_id].append(raw_id)

        for memory_id, raw_ids in memory_to_raw.items():
            if len(raw_ids) > 1:
                independent_collisions.append(
                    {
                        "frame": record["frame"],
                        "memory_id": memory_id,
                        "raw_ids": raw_ids,
                    }
                )

    # ================================================================
    # HISTORICAL MAPPING AUDIT
    # ================================================================
    mapping_groups: dict[int, list[int]] = defaultdict(list)
    for raw_id, memory_id in raw_to_memory_id.items():
        mapping_groups[memory_id].append(raw_id)

    historical_aliases = {
        memory_id: raw_ids
        for memory_id, raw_ids in mapping_groups.items()
        if len(raw_ids) > 1
    }

    # ================================================================
    # RECOVERY SCORE SUMMARY
    # ================================================================
    if recovery_events:
        scores = [event["score"] for event in recovery_events]
        avg_score = round(float(np.mean(scores)), 4)
        min_score = round(float(np.min(scores)), 4)
        max_score = round(float(np.max(scores)), 4)
    else:
        avg_score = None
        min_score = None
        max_score = None

    avg_detections = total_detections / max(frame_number, 1)

    return {
        "mode": "Adaptive Memory Tracking",
        "model_path": model_path,
        "tracker_config": TRACKER_CONFIG,
        "detection_confidence": DETECTION_CONFIDENCE,
        "image_size": 640,
        "device": device_label,
        "max_missing_frames": MAX_MISSING_FRAMES,
        "max_history": MAX_HISTORY,
        "recovery_threshold": RECOVERY_THRESHOLD,
        "recovery_formula": "0.5 * motion + 0.4 * appearance + 0.1 * time",
        "output_video_path": str(output_path),
        "frames_processed": frame_number,
        "estimated_header_frames": estimated_total_frames,
        "width": width,
        "height": height,
        "resolution": f"{width} x {height}",
        "input_fps": round(fps, 2),
        "fps_is_fallback": fps_is_fallback,
        "total_detections": total_detections,
        "average_detections_per_frame": round(avg_detections, 2),
        "unique_bytetrack_ids": len(seen_raw_ids),
        "memory_ids_created": next_memory_id - 1,
        "recovery_events": recovery_events,
        "recovery_count": len(recovery_events),
        "active_tracks_end": len(active_tracks),
        "lost_tracks_end": len(lost_tracks),
        "internal_collisions": collision_events,
        "independent_collisions": independent_collisions,
        "historical_aliases": historical_aliases,
        "avg_recovery_score": avg_score,
        "min_recovery_score": min_score,
        "max_recovery_score": max_score,
        "processing_time": round(processing_time, 2),
        "processing_fps": round(processing_fps, 2),
        "detections_per_frame": detections_per_frame,
        "active_tracks_per_frame": active_tracks_per_frame,
        "lost_tracks_per_frame": lost_tracks_per_frame,
    }
