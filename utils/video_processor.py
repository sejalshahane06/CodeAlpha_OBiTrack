"""Video validation, metadata inspection, I/O helpers, and optional H.264 conversion."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov"}
DEFAULT_FALLBACK_FPS = 24.0


def is_supported_video(filename: str) -> bool:
    """Return True if the filename has a supported video extension."""
    return Path(filename).suffix.lower() in SUPPORTED_EXTENSIONS


def save_uploaded_bytes(data: bytes, target_path: str | Path) -> Path:
    """Write uploaded video bytes to disk and return the destination Path."""
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def open_video_capture(video_path: str | Path) -> cv2.VideoCapture:
    """Open a video file with OpenCV and verify it can be read."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    if path.stat().st_size == 0:
        raise ValueError("Uploaded video file is empty.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(
            "Could not open the video file. It may be corrupted or use an unsupported codec."
        )
    return cap


def get_video_metadata(video_path: str | Path) -> dict[str, Any]:
    """Inspect a video file and return container metadata and a readability check.

    Note: CAP_PROP_FRAME_COUNT and derived duration come from video headers and
    should be treated as estimates until every frame is decoded.
    """
    path = Path(video_path)
    cap = open_video_capture(path)
    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps_estimated = raw_fps <= 0 or not np.isfinite(raw_fps)
        fps = DEFAULT_FALLBACK_FPS if fps_estimated else raw_fps

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        header_frame_count = int(max(0, cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        if width <= 0 or height <= 0:
            raise ValueError("Video has invalid dimensions (width or height <= 0).")

        # Verify that at least the first frame is actually decodable.
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            raise ValueError("Video appears invalid: unable to decode the first frame.")

        estimated_duration = (
            header_frame_count / fps if header_frame_count > 0 and fps > 0 else None
        )
        file_size_mb = path.stat().st_size / (1024 * 1024)

        return {
            "path": str(path),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "fps": round(fps, 2),
            "raw_fps": fps,
            "fps_is_fallback": fps_estimated,
            "width": width,
            "height": height,
            "resolution": f"{width} x {height}",
            "header_frame_count": header_frame_count,
            "estimated_duration_seconds": (
                round(estimated_duration, 2) if estimated_duration is not None else None
            ),
            "file_size_mb": round(file_size_mb, 2),
        }
    finally:
        cap.release()


def create_video_writer(
    output_path: str | Path,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """Create an mp4v VideoWriter matching the Colab implementation."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    writer_fps = fps if (fps is not None and fps > 0 and np.isfinite(fps)) else DEFAULT_FALLBACK_FPS
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        writer_fps,
        (int(width), int(height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video writer for: {path}")
    return writer


def is_ffmpeg_available() -> bool:
    """Return True if an FFmpeg executable is discoverable on PATH."""
    return shutil.which("ffmpeg") is not None


def convert_to_h264(
    input_path: str | Path,
    output_path: str | Path,
    timeout_seconds: int = 300,
) -> tuple[bool, str | None, str]:
    """Transcode an mp4v video into an H.264 copy for browser preview if FFmpeg exists.

    The original mp4v file at input_path is preserved unchanged.

    Returns:
        (success, preview_path_or_None, status_message)
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return (
            False,
            None,
            "FFmpeg is not installed on this system. The original mp4v output was saved "
            "and is available for download; browser playback may require FFmpeg H.264 transcoding.",
        )

    src = Path(input_path)
    dst = Path(output_path)
    if not src.exists():
        return False, None, f"Source video does not exist: {src}"

    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(dst),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        if dst.exists():
            dst.unlink(missing_ok=True)
        return (
            False,
            None,
            "FFmpeg H.264 conversion timed out. The original mp4v video is still ready to download.",
        )
    except OSError as exc:
        if dst.exists():
            dst.unlink(missing_ok=True)
        return (
            False,
            None,
            f"FFmpeg could not be executed ({exc}). The original mp4v video is still ready to download.",
        )

    if result.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
        if dst.exists():
            dst.unlink(missing_ok=True)
        stderr_tail = (result.stderr or "").strip().splitlines()
        detail = stderr_tail[-1] if stderr_tail else "unknown error"
        return (
            False,
            None,
            f"FFmpeg H.264 conversion failed ({detail}). The original mp4v video is still ready to download.",
        )

    return True, str(dst), "H.264 browser-compatible preview generated with FFmpeg."


def extract_preview_frames(
    video_path: str | Path,
    max_frames: int = 4,
) -> list[tuple[int, np.ndarray]]:
    """Extract evenly spaced RGB frames from a processed video for fallback visual inspection."""
    cap = open_video_capture(video_path)
    frames: list[tuple[int, np.ndarray]] = []
    try:
        total = int(max(0, cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if total <= 0:
            idx = 0
            while len(frames) < max_frames:
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                idx += 1
                frames.append((idx, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            return frames

        count = min(max_frames, total)
        if count == 1:
            target_indices = [0]
        else:
            target_indices = sorted(
                {int(round(i * (total - 1) / (count - 1))) for i in range(count)}
            )

        for target in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ret, bgr = cap.read()
            if ret and bgr is not None:
                frames.append((target + 1, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        return frames
    finally:
        cap.release()


def safe_remove_file(path: str | Path | None) -> None:
    """Remove a file if it exists, ignoring missing files or transient OS locks."""
    if not path:
        return
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
