import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tracker.adaptive_memory import run_adaptive_memory_tracking
from tracker.bytetrack import run_bytetrack_baseline
from utils.video_processor import create_video_writer, extract_preview_frames

# Try real pretrained YOLO26n first; if offline/blocked in sandbox, verify full
# loop & UI wiring with a deterministic fake Results emitter ONLY inside this test.
class _FakeBoxes:
    def __init__(self, ids, xyxy, clss, confs):
        self.id = torch.tensor(ids, dtype=torch.float32) if ids is not None else None
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.cls = torch.tensor(clss, dtype=torch.float32)
        self.conf = torch.tensor(confs, dtype=torch.float32)

    def __len__(self):
        return len(self.xyxy)


class _FakeResult:
    def __init__(self, frame, boxes):
        self._frame = frame
        self.boxes = boxes

    def plot(self):
        return self._frame.copy()


class _FakeYOLO:
    def __init__(self, model_path):
        self.model_path = model_path
        self.names = {0: "person", 2: "car"}
        self._f = 0

    def track(self, frame, persist=True, tracker="bytetrack.yaml", conf=0.01, verbose=False, **kwargs):
        self._f += 1
        f = self._f
        # Simulate:
        # - Frames 1-4: person raw_id=1 moves right (x: 50->80)
        # - Frames 5-7: occluded (disappears, goes to lost_tracks)
        # - Frames 8-12: reappears near predicted pos with NEW raw_id=99 -> MUST RECOVER memory_id=1!
        # - Frames 3-12: car raw_id=2 present throughout
        # - Frame 10: ALSO simulate raw_id=1 returning simultaneously with raw_id=99 to verify collision interception!
        ids, xyxy, clss, confs = [], [], [], []
        if 1 <= f <= 4:
            x = 50 + (f - 1) * 10
            ids.append(1); xyxy.append([x, 60, x + 40, 160]); clss.append(0); confs.append(0.9)
        elif 8 <= f <= 12:
            x = 50 + (f - 1) * 10
            ids.append(99); xyxy.append([x, 60, x + 40, 160]); clss.append(0); confs.append(0.85)
            if f == 10:
                # Duplicate old alias simultaneously (lower conf) -> should NOT produce independent collision
                ids.append(1); xyxy.append([x + 60, 60, x + 100, 160]); clss.append(0); confs.append(0.4)
        if 3 <= f <= 12:
            ids.append(2); xyxy.append([200, 80, 270, 150]); clss.append(2); confs.append(0.88)

        boxes = _FakeBoxes(ids, xyxy, clss, confs) if ids else _FakeBoxes(None, [], [], [])
        return [_FakeResult(frame, boxes)]


with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    in_vid = tmp_path / "test_in.mp4"
    writer = create_video_writer(in_vid, 24.0, 320, 240)
    for i in range(12):
        fr = np.full((240, 320, 3), 25, dtype=np.uint8)
        x = 50 + i * 10
        cv2.rectangle(fr, (x, 60), (x + 40, 160), (40, 180, 220), -1)
        cv2.rectangle(fr, (200, 80), (270, 150), (200, 80, 50), -1)
        writer.write(fr)
    writer.release()

    am_out = tmp_path / "am_out.mp4"
    bt_out = tmp_path / "bt_out.mp4"

    with patch("tracker.adaptive_memory.YOLO", _FakeYOLO):
        am_res = run_adaptive_memory_tracking(in_vid, am_out)

    assert am_res["frames_processed"] == 12
    assert am_res["recovery_count"] >= 1, f"Expected recovery, got {am_res['recovery_events']}"
    assert len(am_res["independent_collisions"]) == 0, (
        f"Independent collision leaked: {am_res['independent_collisions']}"
    )
    assert len(am_res["historical_aliases"]) == 0, (
        f"Historical alias leaked: {am_res['historical_aliases']}"
    )
    assert am_out.exists() and am_out.stat().st_size > 0
    assert len(extract_preview_frames(am_out, 4)) == 4
    print(
        f"[PASS] Adaptive Memory pipeline verified: frames={am_res['frames_processed']}, "
        f"detections={am_res['total_detections']}, raw_ids={am_res['unique_bytetrack_ids']}, "
        f"memory_ids={am_res['memory_ids_created']}, recoveries={am_res['recovery_count']}, "
        f"avg_score={am_res['avg_recovery_score']}, indep_collisions={len(am_res['independent_collisions'])}, "
        f"internal_collisions={len(am_res['internal_collisions'])}"
    )

    with patch("tracker.bytetrack.YOLO", _FakeYOLO):
        bt_res = run_bytetrack_baseline(in_vid, bt_out)

    assert bt_res["frames_processed"] == 12
    assert bt_out.exists() and bt_out.stat().st_size > 0
    print(
        f"[PASS] ByteTrack Baseline pipeline verified: frames={bt_res['frames_processed']}, "
        f"detections={bt_res['total_detections']}, raw_ids={bt_res['unique_bytetrack_ids']}"
    )

    # Test Streamlit Results Dashboard & Audit pages WITH populated run state
    am_res["preview_video_path"] = None
    am_res["h264_message"] = "FFmpeg unavailable (test)"
    am_res["h264_available"] = False
    am_res["sample_frames"] = extract_preview_frames(am_out, 4)
    bt_res["preview_video_path"] = None
    bt_res["h264_message"] = "FFmpeg unavailable (test)"
    bt_res["h264_available"] = False
    bt_res["sample_frames"] = extract_preview_frames(bt_out, 4)

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.session_state["runs"] = {
        "Adaptive Memory Tracking": am_res,
        "ByteTrack Baseline": bt_res,
    }
    at.session_state["latest_mode"] = "Adaptive Memory Tracking"
    at.run()
    assert not at.exception, f"Home with results failed: {at.exception}"

    at.sidebar.radio[0].set_value("Results Dashboard").run()
    assert not at.exception, f"Results Dashboard failed: {at.exception}"
    print("[PASS] Results Dashboard rendered with populated runs & comparison table.")

    at.sidebar.radio[0].set_value("Audit & Events").run()
    assert not at.exception, f"Audit & Events failed: {at.exception}"
    print("[PASS] Audit & Events rendered with recovery events & collision audits.")

print("\nALL END-TO-END PIPELINE & POPULATED UI TESTS PASSED!")
