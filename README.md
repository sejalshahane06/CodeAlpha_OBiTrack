# Category-Aware Adaptive Track Memory for Real-Time Multi-Object Tracking

**TrackMemory Studio** is a modular Streamlit web application built for an academic internship project on identity continuity in real-time multi-object tracking (MOT). It runs **pretrained YOLO26n** (no training or fine-tuning) with both a **ByteTrack Baseline** and the custom **Category-Aware Adaptive Track Memory** pipeline preserved from the tested Google Colab implementation (`Cell 41 / In[43]`).

---

## Project Objective

Standard online trackers such as ByteTrack frequently assign new track IDs after short occlusions, motion blur, or temporary missed detections. This application lets users upload a video (`.mp4`, `.avi`, `.mov`), execute both tracking modes under consistent detection settings (`conf=0.01`, `bytetrack.yaml`), inspect identity recovery and collision audits, compare measured outputs side by side, and download the annotated videos and recovery logs.

---

## System Architecture

```text
object tracking/
├── app.py                        # Dark-theme Streamlit UI (4 pages: Run, Results, Audit, Methodology)
├── requirements.txt              # Python package requirements
├── .gitignore                    # Excludes 286 MB notebook, model weights, caches, and generated videos
├── .streamlit/
│   └── config.toml               # Dark theme configuration and 500 MB upload limit
├── tracker/
│   ├── __init__.py
│   ├── adaptive_memory.py        # Exact Cell 41 (In[43]) Adaptive Memory Tracking implementation
│   └── bytetrack.py              # ByteTrack Baseline using pretrained YOLO26n
└── utils/
    ├── __init__.py
    └── video_processor.py        # Video validation, metadata, mp4v writer, optional FFmpeg H.264 preview
```

### Pipeline Flow

1. **Video Upload & Validation (`utils/video_processor.py`)** — Validates `.mp4`, `.avi`, or `.mov` files, checks container readability by decoding the first frame, and reports header metadata (clearly marked as estimates where appropriate).
2. **Detection & Short-Term Association (`yolo26n.pt` + `bytetrack.yaml`)** — Runs pretrained YOLO26n with standard Ultralytics ByteTrack at `conf=0.01` for both modes.
3. **ByteTrack Baseline (`tracker/bytetrack.py`)** — Tracks frame detections with ByteTrack (`imgsz=640`, `conf=0.01`), records raw track IDs and detection counts, and renders annotated frames via `result.plot()`.
4. **Adaptive Memory Tracking (`tracker/adaptive_memory.py`)** — Adds a category-aware memory layer on top of ByteTrack outputs:
   - Maintains object class, bounding box, center, confidence, L1-normalized 16×16 H–S HSV histogram, bounded center history (`MAX_HISTORY = 30`), and `last_seen` frame.
   - Resolves known ByteTrack IDs in descending confidence order with a strict **one-memory-ID-per-frame** rule.
   - Matches unresolved detections to eligible lost tracks using global **Hungarian assignment** (`scipy.optimize.linear_sum_assignment`).
   - Retires stale ByteTrack aliases before reassigning a recovered memory ID (`retire_old_aliases`).
   - Expires lost tracks missing for more than `45` frames.
   - Runs three verification audits: internal collision interceptions, independent per-frame collision audit, and final historical alias audit.
5. **Output Encoding & Preview** — Preserves the original `mp4v` annotated video for download. When `ffmpeg` is installed on `PATH`, an additional H.264 (`yuv420p`, `faststart`) copy is generated for in-browser playback; otherwise, evenly spaced frames extracted directly from the `mp4v` output are shown alongside the download button.

---

## Recovery Formula & Locked Parameters

The Adaptive Memory recovery score matches the tested Colab implementation (`Cell 41 / In[43]`) exactly:


$$
S_{\text{recovery}} = \mathrm{clip}\left(0.5 \cdot S_{\text{motion}} + 0.4 \cdot S_{\text{appearance}} + 0.1 \cdot S_{\text{time}},\,0,\,1\right)
$$

### Hard Gates (score returns `0.0` if violated)
- **Category compatibility:** `track["class"] == detection["class"]`
- **Missing duration:** `0 < missing_frames <= 45`
- **Spatial gate:** `distance <= 50 + missing_frames * 8` (pixels between predicted and detected center)
- **Acceptance threshold:** `S_recovery >= 0.72`

### Component Definitions
- **Motion prediction & score:** Two-point constant-velocity linear extrapolation using `history[-2]` and `history[-1]` (falls back to last known center when fewer than 2 points exist or `elapsed <= 0`). `motion_score = 1 - distance / max_distance`.
- **Appearance similarity:** 2D HSV Hue–Saturation histogram (`bins=[16, 16]`, `ranges=[0, 180, 0, 256]`, `cv2.NORM_L1`, `alpha=1`) compared via `cv2.HISTCMP_CORREL`, rescaled to `clip((corr + 1) / 2, 0, 1)` (`0.5` if either histogram is missing).
- **Temporal penalty:** `time_score = 1 - missing_frames / 45`.
- **Hungarian cost matrix:** `1 - score` where `score >= 0.72`, otherwise `1e6`; matches accepted only where `cost < 1e6`.

### Locked Configuration

| Parameter | Value |
|---|---|
| Detector weights | `yolo26n.pt` (pretrained only; no training/fine-tuning) |
| Tracker config | `bytetrack.yaml` (`track_high_thresh=0.25`, `track_low_thresh=0.1`, `new_track_thresh=0.25`, `track_buffer=30`, `match_thresh=0.8`, `fuse_score=True`) |
| Detection confidence | `0.01` (both modes) |
| `MAX_MISSING_FRAMES` | `45` |
| `MAX_HISTORY` | `30` |
| `RECOVERY_THRESHOLD` | `0.72` |
| Weights (motion / appearance / time) | `0.5 / 0.4 / 0.1` |
| Output video codec | `mp4v` (+ optional H.264 preview copy via FFmpeg) |

---

## Installation & Execution

### Prerequisites
- Python 3.10+ (tested on Python 3.14.4)
- Optional: [FFmpeg](https://ffmpeg.org/) on `PATH` for browser-compatible H.264 preview copies (e.g., `winget install Gyan.FFmpeg` on Windows)

### Setup

```bash
git clone <your-repo-url>
cd "object tracking"

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

On the first run, Ultralytics automatically downloads the pretrained `yolo26n.pt` weights if they are not already present in the working directory.

> **Headless Linux / Cloud Deployment Note:** `requirements.txt` uses `opencv-python` for local desktop compatibility. For headless Linux containers without `libGL.so.1`, replace it with `opencv-python-headless` or install system GL libraries.

---

## Reference Colab Results & Scope Limitations

No ground-truth annotations are bundled with this project or uploaded videos. The figures below are **reference outputs recorded in the original Colab notebook** (Tesla T4 GPU) on a single 240-frame, `1280 × 720`, `24.0` FPS test video — not general benchmark guarantees. When you run TrackMemory Studio, **all displayed metrics are computed live from your uploaded video**.

| Metric | ByteTrack Baseline (Colab Cell 16, `conf=0.01`) | Adaptive Memory (Colab Cell 41 / `In[43]`, `conf=0.01`) |
|---|---:|---:|
| Frames processed | 240 | 240 |
| Total detections | 5,245 | 5,245 |
| Unique ByteTrack IDs | 103 | 103 |
| Memory IDs created | N/A | 78 |
| Recovery events | N/A | 29 |
| Internal / Independent / Multi-alias collisions | N/A | 0 / 0 / 0 |
| Avg recovery score (min – max) | N/A | 0.8298 (0.7318 – 0.9326) |
| Processing time / FPS (Tesla T4) | 11.16 s / 21.51 FPS | 9.82 s / 24.44 FPS |

**Note:** N/A indicates that the metric is not applicable to the standard ByteTrack baseline because it does not implement the proposed adaptive memory, identity recovery, recovery scoring, or custom collision-audit mechanisms. These metrics are evaluated only for the Adaptive Memory pipeline.

### Honest Evaluation Scope & Limitations
- **No IDF1, MOTA, or HOTA claims:** Standard MOT accuracy metrics require human-annotated ground-truth bounding boxes and identities. This application intentionally **omits** IDF1, MOTA, and HOTA rather than fabricating or estimating them.
- **Detection count definition:** ByteTrack Baseline counts `len(boxes)` per frame (matching Colab Cells 13/16), while Adaptive Memory counts detections that have an assigned ByteTrack ID (`boxes.id is not None`, matching Cell 41). Counts can differ slightly on videos containing untracked boxes.
- **Pretrained detector only:** `yolo26n.pt` is used strictly as released by Ultralytics without custom training or fine-tuning.
- **Appearance & motion sensitivity:** Two-point constant-velocity prediction can overshoot during abrupt direction changes or camera shake, and H–S HSV histograms are sensitive to strong lighting shifts and visually similar objects.
- **Header metadata estimates:** Container duration and frame counts shown before processing are read from video headers and labeled as *Estimates*; exact processed frame counts are reported after decoding.
- **Hardware-dependent FPS:** CPU-only execution runs slower than the Colab Tesla T4 GPU measurements above.

---

## Notes on Large Files & Repository Hygiene

The original development notebook (`Untitled4.ipynb`, ~286 MB due to embedded video previews) and pretrained weights (`yolo26n.pt`) are excluded via `.gitignore` to keep the repository lightweight and compliant with GitHub's 100 MB file-size limit.
