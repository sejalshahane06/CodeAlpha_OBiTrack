import math
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tracker.adaptive_memory import (
    DETECTION_CONFIDENCE,
    MAX_HISTORY,
    MAX_MISSING_FRAMES,
    MODEL_PATH,
    RECOVERY_THRESHOLD,
    TRACKER_CONFIG,
    appearance_feature,
    appearance_similarity,
    center_of,
    global_identity_assignment,
    predict_position,
    recovery_score,
)
from tracker.bytetrack import DETECTION_CONFIDENCE as BT_CONF, MODEL_PATH as BT_MODEL
from utils.video_processor import (
    convert_to_h264,
    create_video_writer,
    extract_preview_frames,
    get_video_metadata,
    is_supported_video,
)

# 1. Exact constant verification
assert MODEL_PATH == "yolo26n.pt"
assert BT_MODEL == "yolo26n.pt"
assert TRACKER_CONFIG == "bytetrack.yaml"
assert DETECTION_CONFIDENCE == 0.01
assert BT_CONF == 0.01
assert MAX_MISSING_FRAMES == 45
assert MAX_HISTORY == 30
assert RECOVERY_THRESHOLD == 0.72
print("[PASS] Constants match Cell 41 (In[43]) exactly.")

# 2. center_of
assert center_of([10, 20, 30, 60]) == (20.0, 40.0)
print("[PASS] center_of verified.")

# 3. HSV histogram & similarity
img = np.zeros((100, 100, 3), dtype=np.uint8)
img[:, :] = (255, 0, 0)  # solid blue
hist1 = appearance_feature(img, [10, 10, 80, 80])
assert hist1 is not None
assert hist1.shape == (16, 16)
assert abs(float(hist1.sum()) - 1.0) < 1e-5
assert appearance_feature(img, [500, 500, 600, 600]) is None
assert appearance_similarity(None, hist1) == 0.5
assert appearance_similarity(hist1, None) == 0.5
assert appearance_similarity(None, None) == 0.5
# Uniform constant histogram can yield NaN/0 correlation in OpenCV; test varied texture
rng = np.random.default_rng(42)
tex = rng.integers(0, 255, size=(100, 100, 3), dtype=np.uint8)
h_tex = appearance_feature(tex, [0, 0, 100, 100])
sim_self = appearance_similarity(h_tex, h_tex)
assert abs(sim_self - 1.0) < 1e-5, f"Expected ~1.0, got {sim_self}"
print(f"[PASS] HSV histogram & similarity verified (self-sim={sim_self:.6f}).")

# 4. Motion prediction
track = {
    "class": "person",
    "center": (120.0, 100.0),
    "history": [(90, 100.0, 100.0), (95, 110.0, 100.0), (100, 120.0, 100.0)],
    "last_seen": 100,
    "appearance": None,
}
pred = predict_position(track, 105)
assert pred == (130.0, 100.0), f"Expected (130.0, 100.0), got {pred}"
# Single history point fallback
track_short = {"center": (50.0, 60.0), "history": [(1, 50.0, 60.0)]}
assert predict_position(track_short, 5) == (50.0, 60.0)
print("[PASS] Motion prediction verified.")

# 5. Exact Cell 41 recovery score math (0.5 * motion + 0.4 * appearance + 0.1 * time)
det = {"class": "person", "center": (125.0, 100.0), "appearance": None}
sc = recovery_score(track, det, 105)
missing = 5
max_dist = 50 + missing * 8  # 90
dist = math.dist((130.0, 100.0), (125.0, 100.0))  # 5
expected = 0.5 * (1 - dist / max_dist) + 0.4 * 0.5 + 0.1 * (1 - missing / 45)
assert abs(sc - expected) < 1e-12, f"Expected {expected}, got {sc}"
# Gate checks
assert recovery_score(track, {"class": "car", "center": (130.0, 100.0), "appearance": None}, 105) == 0.0
assert recovery_score(track, det, 100) == 0.0  # missing <= 0
assert recovery_score(track, det, 146) == 0.0  # missing > 45
assert recovery_score(track, {"class": "person", "center": (999.0, 999.0), "appearance": None}, 105) == 0.0
print(f"[PASS] Exact recovery score formula & gates verified (score={sc:.6f}).")

# 6. Hungarian assignment respects RECOVERY_THRESHOLD=0.72 and 1-to-1 matching
lost = {
    1: track,
    2: {
        "class": "person",
        "center": (400.0, 400.0),
        "history": [(95, 390.0, 400.0), (100, 400.0, 400.0)],
        "last_seen": 100,
        "appearance": None,
    },
}
dets = [
    {"class": "person", "center": (130.0, 100.0), "appearance": None},  # score = 0.5*1 + 0.4*0.5 + 0.1*(40/45) = 0.7889
    {"class": "person", "center": (410.0, 400.0), "appearance": None},  # score = 0.7889
    {"class": "person", "center": (800.0, 800.0), "appearance": None},  # unmatched
]
matches = global_identity_assignment(dets, lost, 105)
assert len(matches) == 2
assert {m["memory_id"] for m in matches} == {1, 2}
assert all(m["score"] >= RECOVERY_THRESHOLD for m in matches)
print(f"[PASS] Hungarian assignment verified: {matches}")

# 7. Video utilities validation & synthetic video I/O
assert is_supported_video("clip.MP4")
assert is_supported_video("clip.avi")
assert is_supported_video("clip.Mov")
assert not is_supported_video("clip.mkv")
assert not is_supported_video("doc.txt")

with tempfile.TemporaryDirectory() as tmp:
    bad_file = Path(tmp) / "corrupt.mp4"
    bad_file.write_bytes(b"not a real video file")
    try:
        get_video_metadata(bad_file)
        raise AssertionError("Expected ValueError for corrupt video")
    except ValueError:
        pass

    empty_file = Path(tmp) / "empty.mp4"
    empty_file.write_bytes(b"")
    try:
        get_video_metadata(empty_file)
        raise AssertionError("Expected ValueError for empty video")
    except ValueError:
        pass

    # Write a tiny valid 12-frame synthetic MP4
    syn_in = Path(tmp) / "synthetic.mp4"
    writer = create_video_writer(syn_in, 24.0, 320, 240)
    for i in range(12):
        frame = np.full((240, 320, 3), 30, dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 10, 80), (80 + i * 10, 180), (0, 200, 255), -1)
        writer.write(frame)
    writer.release()

    meta = get_video_metadata(syn_in)
    assert meta["width"] == 320 and meta["height"] == 240
    assert meta["header_frame_count"] == 12
    assert meta["estimated_duration_seconds"] == 0.5
    print(f"[PASS] Video metadata extraction verified: {meta['resolution']}, {meta['fps']} FPS, ~{meta['estimated_duration_seconds']}s.")

    frames = extract_preview_frames(syn_in, max_frames=4)
    assert len(frames) == 4
    assert frames[0][1].shape == (240, 320, 3)
    print(f"[PASS] Fallback preview frame extraction verified ({len(frames)} frames).")

    ok, h264_path, msg = convert_to_h264(syn_in, Path(tmp) / "out_h264.mp4")
    print(f"[PASS] FFmpeg graceful handling verified (ok={ok}, msg={msg})")

print("\nALL UNIT & VIDEO I/O TESTS PASSED!")
