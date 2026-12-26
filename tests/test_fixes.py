import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app as app_mod

# 1. Verify deferred file reader returns exact bytes & closes handle cleanly
with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp) / "sample.mp4"
    payload = b"0123456789abcdef" * 100
    p.write_bytes(payload)
    reader = app_mod._make_file_reader(p)
    assert callable(reader)
    assert reader() == payload
    p.unlink()  # must succeed immediately on Windows (no dangling handle!)
    assert not p.exists()
print("[PASS] Deferred file reader returns exact bytes and releases handle.")

# 2. Verify duplicate-frame recoveries, custom h264 failure message, explicit headings, and formatted raw_ids
with tempfile.TemporaryDirectory() as tmp:
    tmp_path = Path(tmp)
    vid_file = tmp_path / "am_test_output.mp4"
    vid_file.write_bytes(b"fake-video-bytes-for-dl-widget")

    am_res = {
        "mode": "Adaptive Memory Tracking",
        "model_path": "yolo26n.pt",
        "tracker_config": "bytetrack.yaml",
        "detection_confidence": 0.01,
        "image_size": 640,
        "device": "CPU",
        "output_video_path": str(vid_file),
        "preview_video_path": None,
        "h264_available": False,
        "h264_message": "FFmpeg H.264 conversion timed out. The original mp4v video is still ready to download.",
        "sample_frames": [],
        "frames_processed": 150,
        "estimated_header_frames": 150,
        "width": 320,
        "height": 240,
        "resolution": "320 x 240",
        "input_fps": 24.0,
        "fps_is_fallback": False,
        "total_detections": 300,
        "average_detections_per_frame": 2.0,
        "unique_bytetrack_ids": 10,
        "memory_ids_created": 8,
        "recovery_events": [
            {"frame": 120, "memory_id": 1, "new_byte_track_id": 11, "score": 0.81},
            {"frame": 120, "memory_id": 2, "new_byte_track_id": 12, "score": 0.79},
            {"frame": 135, "memory_id": 3, "new_byte_track_id": 13, "score": 0.88},
        ],
        "recovery_count": 3,
        "active_tracks_end": 5,
        "lost_tracks_end": 1,
        "internal_collisions": [{"frame": 100, "memory_id": 2, "raw_id": 9}],
        "independent_collisions": [{"frame": 100, "memory_id": 2, "raw_ids": [2, 9]}],
        "historical_aliases": {},
        "avg_recovery_score": 0.8267,
        "min_recovery_score": 0.79,
        "max_recovery_score": 0.88,
        "processing_time": 1.25,
        "processing_fps": 120.0,
        "detections_per_frame": [2] * 150,
        "active_tracks_per_frame": [2] * 150,
        "lost_tracks_per_frame": [0] * 150,
    }

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.session_state["runs"] = {"Adaptive Memory Tracking": am_res}
    at.session_state["latest_mode"] = "Adaptive Memory Tracking"
    at.run()
    at.sidebar.radio[0].set_value("Results Dashboard").run()
    assert not at.exception, f"Results Dashboard failed: {at.exception}"

    # Explicit headings contain mode name
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Processed Output Video — Adaptive Memory Tracking" in md_text
    assert "Measured Tracking Metrics — Adaptive Memory Tracking" in md_text
    assert "Collision Audit Results — Adaptive Memory Tracking" in md_text

    # Actual h264 failure message is used instead of hardcoded "not available"
    caption_text = "\n".join(c.value for c in at.caption)
    assert "conversion timed out" in caption_text
    assert "not available on this machine" not in caption_text
    print("[PASS] Explicit mode headings and dynamic H.264 failure message verified.")

    # Audit & Events with duplicate frame 120 recoveries + independent collision formatting
    at.sidebar.radio[0].set_value("Audit & Events").run()
    assert not at.exception, f"Audit & Events failed: {at.exception}"
    rec_table = at.dataframe[0].value
    assert list(rec_table["Event #"]) == [1, 2, 3]
    assert list(rec_table["Frame"]) == [120, 120, 135]
    indep_table = at.dataframe[2].value
    assert indep_table["Raw ByteTrack IDs"].iloc[0] == "2, 9"
    print("[PASS] Unique event indexing (no duplicate-frame stacking) and collision formatting verified.")

    # 3. Verify failed re-run preserves previous successful run and video file!
    prev_out = tmp_path / "prev_am_output.mp4"
    prev_out.write_bytes(b"original-good-output")
    at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at2.session_state["work_dir"] = str(tmp_path)
    at2.session_state["video_hash"] = "abc123"
    at2.session_state["input_video_path"] = str(tmp_path / "input.mp4")
    at2.session_state["video_meta"] = {
        "filename": "clip.mp4",
        "extension": ".mp4",
        "resolution": "320 x 240",
        "fps": 24.0,
        "fps_is_fallback": False,
        "estimated_duration_seconds": 1.0,
        "header_frame_count": 24,
        "file_size_mb": 0.1,
    }
    good_run = dict(am_res, output_video_path=str(prev_out), frames_processed=99)
    at2.session_state["runs"] = {"Adaptive Memory Tracking": good_run}
    at2.session_state["latest_mode"] = "Adaptive Memory Tracking"

    def _boom(**kwargs):
        # Simulate writing a partial output before crashing
        Path(kwargs["output_path"]).write_bytes(b"partial-bad")
        raise RuntimeError("Simulated inference error")

    with patch("app.run_adaptive_memory_tracking", side_effect=_boom):
        at2.run()
        at2.button[0].click().run()

    assert not at2.exception, f"Failed rerun crashed UI: {at2.exception}"
    assert prev_out.exists() and prev_out.read_bytes() == b"original-good-output"
    assert at2.session_state["runs"]["Adaptive Memory Tracking"]["frames_processed"] == 99
    err_text = "\n".join(e.value for e in at2.error)
    assert "preserved" in err_text.lower()
    # Ensure partial failed output was cleaned up
    leftover = [f.name for f in tmp_path.glob("adaptive_memory_*_output.mp4")]
    assert leftover == [], f"Partial failed output not cleaned up: {leftover}"
    print("[PASS] Failed re-run preserves previous successful run & output and cleans up partial file.")

print("\nALL TARGETED REGRESSION TESTS PASSED!")
