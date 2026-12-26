"""Category-Aware Adaptive Track Memory — Streamlit Web Application.

Runs pretrained YOLO26n with standard ByteTrack baseline and the exact
Category-Aware Adaptive Track Memory pipeline preserved from Cell 41 (In[43]).
"""

from __future__ import annotations

import hashlib
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import torch

from tracker.adaptive_memory import (
    DETECTION_CONFIDENCE as AM_CONF,
    MAX_HISTORY,
    MAX_MISSING_FRAMES,
    MODEL_PATH,
    RECOVERY_THRESHOLD,
    TRACKER_CONFIG,
    WEIGHT_APPEARANCE,
    WEIGHT_MOTION,
    WEIGHT_TIME,
    run_adaptive_memory_tracking,
)
from tracker.bytetrack import (
    DETECTION_CONFIDENCE as BT_CONF,
    IMAGE_SIZE as BT_IMGSZ,
    run_bytetrack_baseline,
)
from utils.video_processor import (
    SUPPORTED_EXTENSIONS,
    convert_to_h264,
    extract_preview_frames,
    get_video_metadata,
    is_ffmpeg_available,
    is_supported_video,
    safe_remove_file,
    save_uploaded_bytes,
)

MODE_ADAPTIVE = "Adaptive Memory Tracking"
MODE_BYTETRACK = "ByteTrack Baseline"

PAGE_RUN = "Run Tracking"
PAGE_RESULTS = "Results Dashboard"
PAGE_AUDIT = "Audit & Events"
PAGE_METHODOLOGY = "Methodology"

# ================================================================
# PAGE CONFIG & DARK ACADEMIC THEME CSS
# ================================================================

st.set_page_config(
    page_title="Category-Aware Adaptive Track Memory",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid #1E293B;
    }

    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #111D35 100%);
        border: 1px solid #1E293B;
        border-radius: 14px;
        padding: 1.4rem 1.65rem;
        margin-bottom: 1.25rem;
    }

    .hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #60A5FA;
        margin-bottom: 0.35rem;
    }

    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
        margin: 0 0 0.4rem 0;
    }

    .hero-subtitle {
        font-size: 0.94rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.5;
    }

    .metric-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        height: 100%;
    }

    .metric-card-accent {
        border-color: rgba(59, 130, 246, 0.45);
        background: linear-gradient(180deg, #111C30 0%, #111827 100%);
    }

    .metric-card-pass {
        border-color: rgba(16, 185, 129, 0.45);
        background: linear-gradient(180deg, #0E2220 0%, #111827 100%);
    }

    .metric-card-warn {
        border-color: rgba(245, 158, 11, 0.45);
        background: linear-gradient(180deg, #241B0E 0%, #111827 100%);
    }

    .metric-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.35rem;
    }

    .metric-label {
        font-size: 0.78rem;
        font-weight: 500;
        color: #94A3B8;
    }

    .metric-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }

    .metric-sub {
        font-size: 0.74rem;
        color: #64748B;
        margin-top: 0.25rem;
    }

    .badge {
        display: inline-block;
        padding: 0.12rem 0.46rem;
        border-radius: 999px;
        font-size: 0.62rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        white-space: nowrap;
    }

    .badge-measured {
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.32);
    }

    .badge-estimate {
        background: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.32);
    }

    .badge-info {
        background: rgba(59, 130, 246, 0.14);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.32);
    }

    .badge-na {
        background: rgba(148, 163, 184, 0.12);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }

    .badge-fail {
        background: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.32);
    }

    .section-title {
        font-size: 1.08rem;
        font-weight: 600;
        color: #E2E8F0;
        margin: 1.15rem 0 0.6rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid #1E293B;
    }

    .note-box {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-left: 3px solid #3B82F6;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        color: #CBD5E1;
        font-size: 0.85rem;
        line-height: 1.5;
        margin: 0.75rem 0;
    }

    .sidebar-card {
        background: #0B1120;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.75rem 0.85rem;
        font-size: 0.8rem;
        color: #CBD5E1;
        line-height: 1.55;
        margin-top: 0.5rem;
    }

    .sidebar-card code {
        color: #93C5FD;
        background: rgba(59, 130, 246, 0.1);
        padding: 0.05rem 0.3rem;
        border-radius: 4px;
        font-size: 0.76rem;
    }

    div[data-testid="stFileUploader"] section {
        background: #0F172A;
        border: 1px dashed #334155;
        border-radius: 12px;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ================================================================
# SESSION STATE & HELPERS
# ================================================================

def init_session_state() -> None:
    if "work_dir" not in st.session_state:
        st.session_state["work_dir"] = tempfile.mkdtemp(prefix="adaptive_mot_")
    if "video_hash" not in st.session_state:
        st.session_state["video_hash"] = None
    if "input_video_path" not in st.session_state:
        st.session_state["input_video_path"] = None
    if "video_meta" not in st.session_state:
        st.session_state["video_meta"] = None
    if "runs" not in st.session_state:
        st.session_state["runs"] = {}
    if "latest_mode" not in st.session_state:
        st.session_state["latest_mode"] = None
    if "ffmpeg_available" not in st.session_state:
        st.session_state["ffmpeg_available"] = is_ffmpeg_available()


def cleanup_previous_runs() -> None:
    for run in st.session_state.get("runs", {}).values():
        safe_remove_file(run.get("output_video_path"))
        safe_remove_file(run.get("preview_video_path"))
    st.session_state["runs"] = {}
    st.session_state["latest_mode"] = None


def render_metric_card(
    label: str,
    value: str,
    badge_text: str = "Measured",
    badge_kind: str = "measured",
    subtext: str = "",
    variant: str = "default",
) -> None:
    card_cls = "metric-card"
    if variant == "accent":
        card_cls += " metric-card-accent"
    elif variant == "pass":
        card_cls += " metric-card-pass"
    elif variant == "warn":
        card_cls += " metric-card-warn"

    sub_html = f'<div class="metric-sub">{subtext}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="metric-header">
                <span class="metric-label">{label}</span>
                <span class="badge badge-{badge_kind}">{badge_text}</span>
            </div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">{eyebrow}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "Unavailable"
    if seconds < 60:
        return f"{seconds:.2f} s"
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins}m {secs:.1f}s"


def render_run_execution(selected_mode: str) -> None:
    meta = st.session_state["video_meta"]
    input_path = st.session_state["input_video_path"]
    work_dir = Path(st.session_state["work_dir"])

    safe_slug = "adaptive_memory" if selected_mode == MODE_ADAPTIVE else "bytetrack_baseline"
    run_tag = uuid.uuid4().hex[:8]
    output_path = work_dir / f"{safe_slug}_{run_tag}_output.mp4"
    preview_path = work_dir / f"{safe_slug}_{run_tag}_h264_preview.mp4"
    previous_run = st.session_state["runs"].get(selected_mode)

    progress_bar = st.progress(0.0)
    status_box = st.empty()
    status_box.info(
        f"Loading pretrained `{MODEL_PATH}` and initializing **{selected_mode}**..."
    )

    def on_progress(frame_num: int, est_total: int, info: dict[str, Any]) -> None:
        if est_total > 0:
            frac = min(frame_num / est_total, 1.0)
            frame_label = f"Frame {frame_num} / ~{est_total}"
        else:
            frac = min((frame_num % 100) / 100.0, 0.99)
            frame_label = f"Frame {frame_num}"

        # Throttle UI updates slightly on fast runs while always showing frame 1
        if frame_num == 1 or frame_num % 2 == 0 or (est_total > 0 and frame_num >= est_total):
            progress_bar.progress(frac)
            if selected_mode == MODE_ADAPTIVE:
                status_box.markdown(
                    f"**Processing ({selected_mode})** — {frame_label}  |  "
                    f"Active: `{info['active']}` · Lost: `{info['lost']}` · "
                    f"Recoveries: `{info['recoveries']}`"
                )
            else:
                status_box.markdown(
                    f"**Processing ({selected_mode})** — {frame_label}  |  "
                    f"Detections: `{info['detections']}` · Unique IDs: `{info['unique_ids']}`"
                )

    try:
        if selected_mode == MODE_ADAPTIVE:
            results = run_adaptive_memory_tracking(
                video_path=input_path,
                output_path=output_path,
                model_path=MODEL_PATH,
                progress_callback=on_progress,
            )
        else:
            results = run_bytetrack_baseline(
                video_path=input_path,
                output_path=output_path,
                model_path=MODEL_PATH,
                progress_callback=on_progress,
            )
    except Exception as exc:
        progress_bar.empty()
        status_box.empty()
        safe_remove_file(output_path)
        safe_remove_file(preview_path)
        if previous_run is not None:
            st.error(
                f"Tracking failed: {exc}. Your previous successful **{selected_mode}** "
                "result and video outputs were preserved."
            )
        else:
            st.error(f"Tracking failed: {exc}")
        return

    progress_bar.progress(1.0)
    status_box.info("Finalizing output video and checking browser preview support...")

    # Preserve original mp4v output; create H.264 copy only if FFmpeg exists
    h264_ok, h264_path, h264_msg = convert_to_h264(output_path, preview_path)
    results["preview_video_path"] = h264_path if h264_ok else None
    results["h264_message"] = h264_msg
    results["h264_available"] = h264_ok
    results["input_filename"] = meta["filename"]

    # Extract real keyframes as fallback preview when FFmpeg is unavailable or fails
    if not h264_ok:
        try:
            results["sample_frames"] = extract_preview_frames(output_path, max_frames=4)
        except Exception:
            results["sample_frames"] = []
    else:
        results["sample_frames"] = []

    # Swap in the new successful run before removing the previous run's files
    st.session_state["runs"][selected_mode] = results
    st.session_state["latest_mode"] = selected_mode
    if previous_run is not None:
        safe_remove_file(previous_run.get("output_video_path"))
        safe_remove_file(previous_run.get("preview_video_path"))

    status_box.empty()
    progress_bar.empty()
    st.success(
        f"**{selected_mode}** completed on `{meta['filename']}` — "
        f"{results['frames_processed']} frames processed in {results['processing_time']} s "
        f"({results['processing_fps']} FPS)."
    )


def render_video_metadata_cards(meta: dict[str, Any]) -> None:
    cols = st.columns(5)
    with cols[0]:
        render_metric_card(
            "Resolution",
            meta["resolution"],
            badge_text="Header",
            badge_kind="info",
            subtext=meta["extension"].upper().lstrip("."),
        )
    with cols[1]:
        fps_note = "Fallback 24.0 used" if meta["fps_is_fallback"] else "From video header"
        render_metric_card(
            "Input FPS",
            f"{meta['fps']:.2f}",
            badge_text="Estimate" if meta["fps_is_fallback"] else "Header",
            badge_kind="estimate" if meta["fps_is_fallback"] else "info",
            subtext=fps_note,
        )
    with cols[2]:
        render_metric_card(
            "Duration",
            format_duration(meta["estimated_duration_seconds"]),
            badge_text="Estimate",
            badge_kind="estimate",
            subtext="Header frames / FPS",
        )
    with cols[3]:
        hf = str(meta["header_frame_count"]) if meta["header_frame_count"] > 0 else "Unknown"
        render_metric_card(
            "Frame Count",
            hf,
            badge_text="Estimate",
            badge_kind="estimate",
            subtext="Exact count measured after run",
        )
    with cols[4]:
        render_metric_card(
            "File Size",
            f"{meta['file_size_mb']:.2f} MB",
            badge_text="Measured",
            badge_kind="measured",
            subtext="Uploaded file bytes",
        )


def _make_file_reader(path: Path):
    """Return a zero-arg callable that reads a file only when download is clicked."""
    def _read() -> bytes:
        with open(path, "rb") as fh:
            return fh.read()
    return _read


def render_download_buttons(result: dict[str, Any], key_prefix: str = "") -> None:
    mp4v_path = Path(result["output_video_path"])
    slug = "adaptive_memory" if result["mode"] == MODE_ADAPTIVE else "bytetrack_baseline"

    col_a, col_b = st.columns(2)
    with col_a:
        if mp4v_path.exists():
            size_mb = mp4v_path.stat().st_size / (1024 * 1024)
            st.download_button(
                label=f"Download Original Annotated Video (mp4v · {size_mb:.2f} MB)",
                data=_make_file_reader(mp4v_path),
                file_name=f"{slug}_annotated_mp4v.mp4",
                mime="video/mp4",
                key=f"{key_prefix}_{slug}_dl_mp4v",
                on_click="ignore",
                width="stretch",
                type="primary",
            )
    with col_b:
        preview_path = result.get("preview_video_path")
        if preview_path and Path(preview_path).exists():
            p_path = Path(preview_path)
            p_size_mb = p_path.stat().st_size / (1024 * 1024)
            st.download_button(
                label=f"Download Browser Preview Copy (H.264 · {p_size_mb:.2f} MB)",
                data=_make_file_reader(p_path),
                file_name=f"{slug}_annotated_h264.mp4",
                mime="video/mp4",
                key=f"{key_prefix}_{slug}_dl_h264",
                on_click="ignore",
                width="stretch",
            )
        else:
            st.caption(
                result.get("h264_message")
                or "No H.264 preview copy was generated for this run. "
                "The original `mp4v` file is available for download."
            )


def render_results_summary_block(
    result: dict[str, Any],
    show_video: bool = True,
    key_prefix: str = "summary",
) -> None:
    is_adaptive = result["mode"] == MODE_ADAPTIVE
    mode_label = result["mode"]

    if show_video:
        st.markdown(
            f'<div class="section-title">Processed Output Video — {mode_label}</div>',
            unsafe_allow_html=True,
        )
        preview_path = result.get("preview_video_path")
        if preview_path and Path(preview_path).exists():
            st.video(preview_path)
            st.caption(result["h264_message"])
        else:
            st.info(result["h264_message"])
            sample_frames = result.get("sample_frames") or []
            if sample_frames:
                st.caption(
                    f"Sampled frames extracted directly from the processed `{mode_label}` `mp4v` output video:"
                )
                fcols = st.columns(len(sample_frames))
                for col, (frame_idx, rgb_img) in zip(fcols, sample_frames):
                    with col:
                        st.image(rgb_img, caption=f"Frame {frame_idx}", width="stretch")

        render_download_buttons(result, key_prefix=key_prefix)

    # ---- Measured Core Metrics ----
    st.markdown(
        f'<div class="section-title">Measured Tracking Metrics — {mode_label}</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card(
            "Frames Processed",
            str(result["frames_processed"]),
            badge_text="Measured",
            badge_kind="measured",
            subtext=f"{result['resolution']} · {result['input_fps']} FPS",
        )
    with c2:
        render_metric_card(
            "Total Detections",
            f"{result['total_detections']:,}",
            badge_text="Measured",
            badge_kind="measured",
            subtext=f"Avg {result['average_detections_per_frame']} detections/frame",
        )
    with c3:
        render_metric_card(
            "Processing Time",
            f"{result['processing_time']:.2f} s",
            badge_text="Measured",
            badge_kind="measured",
            subtext=f"Device: {result['device']}",
        )
    with c4:
        render_metric_card(
            "Processing FPS",
            f"{result['processing_fps']:.2f}",
            badge_text="Measured",
            badge_kind="measured",
            subtext="End-to-end frames/sec",
            variant="accent",
        )

    st.write("")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_metric_card(
            "Unique ByteTrack IDs",
            str(result["unique_bytetrack_ids"]),
            badge_text="Measured",
            badge_kind="measured",
            subtext="Distinct raw IDs from ByteTrack",
        )

    if is_adaptive:
        with c6:
            render_metric_card(
                "Memory IDs Created",
                str(result["memory_ids_created"]),
                badge_text="Measured",
                badge_kind="measured",
                subtext=(
                    f"Active end: {result['active_tracks_end']} · "
                    f"Lost end: {result['lost_tracks_end']}"
                ),
                variant="accent",
            )
        with c7:
            render_metric_card(
                "Recovery Events",
                str(result["recovery_count"]),
                badge_text="Measured",
                badge_kind="measured",
                subtext=f"Threshold >= {RECOVERY_THRESHOLD}",
            )
        with c8:
            avg_rec = (
                f"{result['avg_recovery_score']:.4f}"
                if result["avg_recovery_score"] is not None
                else "N/A"
            )
            sub_rec = (
                f"Min {result['min_recovery_score']:.4f} · Max {result['max_recovery_score']:.4f}"
                if result["avg_recovery_score"] is not None
                else "No recoveries occurred"
            )
            render_metric_card(
                "Avg Recovery Score",
                avg_rec,
                badge_text="Measured" if result["avg_recovery_score"] is not None else "None",
                badge_kind="measured" if result["avg_recovery_score"] is not None else "na",
                subtext=sub_rec,
            )

        # ---- Collision Audit ----
        st.markdown(
            f'<div class="section-title">Collision Audit Results — {mode_label}</div>',
            unsafe_allow_html=True,
        )
        n_internal = len(result["internal_collisions"])
        n_indep = len(result["independent_collisions"])
        n_alias = len(result["historical_aliases"])
        all_clean = (n_internal == 0 and n_indep == 0 and n_alias == 0)

        a1, a2, a3 = st.columns(3)
        with a1:
            render_metric_card(
                "Internal Collision Events",
                str(n_internal),
                badge_text="Pass" if n_internal == 0 else "Check",
                badge_kind="measured" if n_internal == 0 else "fail",
                subtext="Intercepted during Step B resolution",
                variant="pass" if n_internal == 0 else "warn",
            )
        with a2:
            render_metric_card(
                "Independent Collision Count",
                str(n_indep),
                badge_text="Pass" if n_indep == 0 else "Alert",
                badge_kind="measured" if n_indep == 0 else "fail",
                subtext="Post-run per-frame duplicate ID audit",
                variant="pass" if n_indep == 0 else "warn",
            )
        with a3:
            render_metric_card(
                "Multi-Alias Memory IDs",
                str(n_alias),
                badge_text="Pass" if n_alias == 0 else "Check",
                badge_kind="measured" if n_alias == 0 else "fail",
                subtext="Final mapping with >1 raw ByteTrack ID",
                variant="pass" if n_alias == 0 else "warn",
            )

        if all_clean:
            st.caption(
                "Audit status: zero simultaneous duplicate memory IDs and zero unretired historical aliases detected."
            )
    else:
        with c6:
            render_metric_card(
                "Memory IDs Created",
                "N/A",
                badge_text="Baseline",
                badge_kind="na",
                subtext="Adaptive Memory disabled",
            )
        with c7:
            render_metric_card(
                "Recovery Events",
                "N/A",
                badge_text="Baseline",
                badge_kind="na",
                subtext="Adaptive Memory disabled",
            )
        with c8:
            render_metric_card(
                "Avg Recovery Score",
                "N/A",
                badge_text="Baseline",
                badge_kind="na",
                subtext="Adaptive Memory disabled",
            )

    # ---- Evaluation Transparency Notice ----
    st.markdown(
        """
        <div class="note-box">
            <strong>Academic Integrity &amp; Metric Scope:</strong>
            All counts, scores, collision audits, processing times, and FPS shown above are
            <strong>measured directly from this run</strong>. Standard MOT benchmark metrics
            (<strong>IDF1, MOTA, HOTA</strong>) are <strong>not computed</strong> because no
            ground-truth annotations are provided with uploaded videos. Detection uses
            <strong>pretrained YOLO26n</strong> weights without training or fine-tuning.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ================================================================
# PAGE RENDERERS
# ================================================================

def page_run_tracking(selected_mode: str) -> None:
    render_hero(
        eyebrow="Internship Project · Multi-Object Tracking",
        title="Category-Aware Adaptive Track Memory",
        subtitle=(
            "Upload a video to run pretrained YOLO26n with either the standard ByteTrack "
            "baseline or the custom Adaptive Memory Tracking pipeline (Cell 41 / In[43])."
        ),
    )

    uploaded = st.file_uploader(
        "Upload a video file (MP4, AVI, or MOV)",
        type=["mp4", "avi", "mov"],
        help="Supported formats: .mp4, .avi, .mov (max 500 MB).",
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        file_hash = hashlib.md5(raw_bytes).hexdigest()

        if not is_supported_video(uploaded.name):
            st.error(
                f"Unsupported file format. Please upload one of: "
                f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )
            return

        if file_hash != st.session_state["video_hash"]:
            cleanup_previous_runs()
            safe_remove_file(st.session_state.get("input_video_path"))

            suffix = Path(uploaded.name).suffix.lower()
            target = Path(st.session_state["work_dir"]) / f"input_{file_hash[:10]}{suffix}"
            try:
                save_uploaded_bytes(raw_bytes, target)
                meta = get_video_metadata(target)
                meta["filename"] = uploaded.name
            except Exception as exc:
                safe_remove_file(target)
                st.session_state["video_hash"] = None
                st.session_state["input_video_path"] = None
                st.session_state["video_meta"] = None
                st.error(f"Invalid video file: {exc}")
                return

            st.session_state["video_hash"] = file_hash
            st.session_state["input_video_path"] = str(target)
            st.session_state["video_meta"] = meta

    meta = st.session_state.get("video_meta")
    if meta is None:
        st.markdown(
            """
            <div class="note-box">
                Upload an <strong>MP4</strong>, <strong>AVI</strong>, or <strong>MOV</strong>
                video above to preview it, inspect its metadata, and run tracking.
                You can switch between <strong>Adaptive Memory Tracking</strong> and
                <strong>ByteTrack Baseline</strong> in the sidebar.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown('<div class="section-title">Uploaded Video Information</div>', unsafe_allow_html=True)
    render_video_metadata_cards(meta)

    st.write("")
    prev_col, ctrl_col = st.columns([1.45, 1])
    with prev_col:
        st.markdown('<div class="section-title">Input Video Preview</div>', unsafe_allow_html=True)
        try:
            st.video(st.session_state["input_video_path"])
        except Exception:
            st.warning(
                "Could not render inline preview for this container/codec, "
                "but OpenCV validated the first frame successfully."
            )

    with ctrl_col:
        st.markdown('<div class="section-title">Execute Tracking</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="sidebar-card" style="margin-top:0;">
                <strong>Selected Mode:</strong> {selected_mode}<br>
                <strong>Detector:</strong> <code>{MODEL_PATH}</code> (pretrained)<br>
                <strong>Tracker:</strong> <code>{TRACKER_CONFIG}</code><br>
                <strong>Confidence:</strong> <code>{AM_CONF}</code> (consistent across modes)<br>
                <strong>Compute:</strong> {"CUDA GPU" if torch.cuda.is_available() else "CPU"}<br>
                <strong>FFmpeg Preview:</strong> {"Available (H.264)" if st.session_state["ffmpeg_available"] else "Not found (mp4v fallback)"}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        run_clicked = st.button(
            f"Run {selected_mode}",
            type="primary",
            width="stretch",
        )

        if selected_mode in st.session_state["runs"]:
            st.caption(
                f"A completed **{selected_mode}** result is available for this video. "
                "Open **Results Dashboard** in the sidebar to review details, or click above to re-run."
            )

        completed_modes = list(st.session_state["runs"].keys())
        if len(completed_modes) == 2:
            st.caption(
                "Both modes have finished on this video — view the side-by-side comparison "
                "in **Results Dashboard**."
            )

    if run_clicked:
        render_run_execution(selected_mode)

    latest = st.session_state.get("latest_mode")
    if latest and latest in st.session_state["runs"]:
        render_results_summary_block(
            st.session_state["runs"][latest],
            show_video=True,
            key_prefix="run_page",
        )


def page_results_dashboard() -> None:
    render_hero(
        eyebrow="Results Dashboard",
        title="Tracking Performance & Output Inspection",
        subtitle=(
            "Inspect processed video outputs, measured identity statistics, collision audits, "
            "per-frame timelines, and direct comparisons across completed runs."
        ),
    )

    runs: dict[str, dict[str, Any]] = st.session_state.get("runs", {})
    if not runs:
        st.info("No tracking results yet. Go to **Run Tracking**, upload a video, and run a mode.")
        return

    mode_options = list(runs.keys())
    default_idx = (
        mode_options.index(st.session_state["latest_mode"])
        if st.session_state.get("latest_mode") in mode_options
        else 0
    )
    active_mode = st.selectbox(
        "Select completed run to inspect",
        options=mode_options,
        index=default_idx,
    )
    result = runs[active_mode]
    render_results_summary_block(result, show_video=True, key_prefix="dashboard_page")

    # ---- Per-Frame Measured Charts ----
    st.markdown('<div class="section-title">Per-Frame Telemetry (Measured)</div>', unsafe_allow_html=True)
    det_series = result.get("detections_per_frame") or []
    if det_series:
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.caption("Detections per frame")
            det_df = pd.DataFrame(
                {"Detections": det_series},
                index=pd.RangeIndex(1, len(det_series) + 1, name="Frame"),
            )
            st.line_chart(det_df, width="stretch", color="#3B82F6")

        with chart_col2:
            if active_mode == MODE_ADAPTIVE and result.get("active_tracks_per_frame") is not None:
                st.caption("Active vs. Lost memory tracks per frame")
                track_df = pd.DataFrame(
                    {
                        "Active": result["active_tracks_per_frame"],
                        "Lost": result["lost_tracks_per_frame"],
                    },
                    index=pd.RangeIndex(1, len(det_series) + 1, name="Frame"),
                )
                st.line_chart(track_df, width="stretch", color=["#10B981", "#F59E0B"])
            else:
                st.caption("Active vs. Lost memory tracks")
                st.info("Track memory lifecycle curves are recorded in Adaptive Memory Tracking mode.")

    # ---- Side-by-Side Comparison (Only when both modes ran on the same video) ----
    if MODE_BYTETRACK in runs and MODE_ADAPTIVE in runs:
        bt = runs[MODE_BYTETRACK]
        am = runs[MODE_ADAPTIVE]
        st.markdown(
            '<div class="section-title">Measured Comparison: ByteTrack Baseline vs. Adaptive Memory</div>',
            unsafe_allow_html=True,
        )
        comp_df = pd.DataFrame(
            [
                ("Frames Processed", str(bt["frames_processed"]), str(am["frames_processed"])),
                ("Total Detections", f"{bt['total_detections']:,}", f"{am['total_detections']:,}"),
                ("Avg Detections / Frame", f"{bt['average_detections_per_frame']:.2f}", f"{am['average_detections_per_frame']:.2f}"),
                ("Unique ByteTrack IDs", str(bt["unique_bytetrack_ids"]), str(am["unique_bytetrack_ids"])),
                ("Final Unique IDs (Memory IDs)", str(bt["unique_bytetrack_ids"]), str(am["memory_ids_created"])),
                ("Recovery Events", "N/A", str(am["recovery_count"])),
                (
                    "Avg Recovery Score",
                    "N/A",
                    f"{am['avg_recovery_score']:.4f}" if am["avg_recovery_score"] is not None else "N/A",
                ),
                ("Independent Collisions", "N/A", str(len(am["independent_collisions"]))),
                ("Processing Time (s)", f"{bt['processing_time']:.2f}", f"{am['processing_time']:.2f}"),
                ("Processing FPS", f"{bt['processing_fps']:.2f}", f"{am['processing_fps']:.2f}"),
            ],
            columns=["Metric (Measured)", MODE_BYTETRACK, MODE_ADAPTIVE],
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)
        st.caption(
            "Both runs used pretrained yolo26n.pt, bytetrack.yaml, and conf=0.01 on the same uploaded video. "
            "No IDF1, MOTA, or HOTA values are shown without ground-truth annotations."
        )


def page_audit_events() -> None:
    render_hero(
        eyebrow="Identity Recovery & Collision Verification",
        title="Audit Logs & Recovery Events",
        subtitle=(
            "Review every recorded identity recovery event, score distribution, internal collision "
            "interception, independent per-frame collision audit, and historical alias check."
        ),
    )

    runs = st.session_state.get("runs", {})
    if MODE_ADAPTIVE not in runs:
        st.info(
            "Run **Adaptive Memory Tracking** first to inspect recovery events and collision audit logs."
        )
        return

    res = runs[MODE_ADAPTIVE]
    rec_events = res.get("recovery_events", [])

    st.markdown('<div class="section-title">Recovery Events</div>', unsafe_allow_html=True)
    if rec_events:
        rc1, rc2, rc3, rc4 = st.columns(4)
        with rc1:
            render_metric_card("Total Recoveries", str(len(rec_events)), "Measured", "measured")
        with rc2:
            render_metric_card("Average Score", f"{res['avg_recovery_score']:.4f}", "Measured", "measured")
        with rc3:
            render_metric_card("Minimum Score", f"{res['min_recovery_score']:.4f}", "Measured", "measured")
        with rc4:
            render_metric_card("Maximum Score", f"{res['max_recovery_score']:.4f}", "Measured", "measured")

        rec_df = pd.DataFrame(rec_events)
        rec_df.insert(0, "Event #", range(1, len(rec_df) + 1))
        rec_df = rec_df.rename(
            columns={
                "frame": "Frame",
                "memory_id": "Recovered Memory ID",
                "new_byte_track_id": "New ByteTrack ID",
                "score": "Recovery Score",
            }
        )
        st.write("")
        event_labels = [
            f"#{int(row['Event #'])} (F{int(row['Frame'])})"
            for _, row in rec_df.iterrows()
        ]
        chart_df = pd.DataFrame(
            {"Recovery Score": rec_df["Recovery Score"].astype(float).tolist()},
            index=pd.Index(event_labels, name="Event"),
        )
        st.caption(
            f"Recovery scores by unique event (acceptance threshold = {RECOVERY_THRESHOLD}; "
            "each event has a unique label so same-frame recoveries do not stack)"
        )
        st.bar_chart(chart_df, width="stretch", color="#10B981", sort=False)

        st.dataframe(rec_df, width="stretch", hide_index=True)
        st.download_button(
            "Download Recovery Events CSV",
            data=rec_df.to_csv(index=False).encode("utf-8"),
            file_name="recovery_events.csv",
            mime="text/csv",
            on_click="ignore",
        )
    else:
        st.info("No recovery events were triggered in this video run.")

    st.markdown('<div class="section-title">Internal Collision Interceptions</div>', unsafe_allow_html=True)
    internal = res.get("internal_collisions", [])
    if internal:
        st.dataframe(pd.DataFrame(internal), width="stretch", hide_index=True)
    else:
        st.success("0 internal collision events recorded during Step B ID resolution.")

    st.markdown('<div class="section-title">Independent Per-Frame Collision Audit</div>', unsafe_allow_html=True)
    indep = res.get("independent_collisions", [])
    if indep:
        st.warning(f"{len(indep)} frame-level duplicate memory ID collisions detected.")
        indep_rows = [
            {
                "Frame": int(ev["frame"]),
                "Memory ID": int(ev["memory_id"]),
                "Raw ByteTrack IDs": ", ".join(map(str, ev["raw_ids"])),
            }
            for ev in indep
        ]
        st.dataframe(pd.DataFrame(indep_rows), width="stretch", hide_index=True)
    else:
        st.success("0 simultaneous duplicate memory IDs across all processed frames.")

    st.markdown('<div class="section-title">Historical Alias Mapping Audit</div>', unsafe_allow_html=True)
    aliases = res.get("historical_aliases", {})
    if aliases:
        alias_rows = [
            {"Memory ID": mid, "Linked ByteTrack IDs": str(rids)}
            for mid, rids in aliases.items()
        ]
        st.dataframe(pd.DataFrame(alias_rows), width="stretch", hide_index=True)
    else:
        st.success("0 memory IDs retained multiple historical ByteTrack aliases at end of run.")


def page_methodology() -> None:
    render_hero(
        eyebrow="Algorithm Specification (Cell 41 / In[43])",
        title="Methodology & Locked Configuration",
        subtitle=(
            "Exact parameters, equations, and verification rules preserved from the tested "
            "Google Colab notebook implementation without modification."
        ),
    )

    st.markdown('<div class="section-title">1. Recovery Score Formula</div>', unsafe_allow_html=True)
    st.latex(
        r"S_{\text{recovery}} = \operatorname{clip}\!\left("
        r"0.5 \cdot S_{\text{motion}} + 0.4 \cdot S_{\text{appearance}} + 0.1 \cdot S_{\text{time}},"
        r"\; 0,\; 1\right)"
    )
    st.markdown(
        f"""
        Hard acceptance gates before scoring (returns `0.0` if violated):
        - **Category compatibility:** `track["class"] == detection["class"]`
        - **Missing window:** `0 < missing_frames <= {MAX_MISSING_FRAMES}`
        - **Spatial gate:** `distance <= 50 + missing_frames * 8` (pixels from predicted center)
        - **Match threshold:** `S_recovery >= {RECOVERY_THRESHOLD}`
        """
    )

    st.markdown('<div class="section-title">2. Component Definitions</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            **Motion Prediction & Score**
            - Tracks store `(frame_number, cx, cy)` capped at the last `30` observations.
            - If fewer than 2 points exist (or `elapsed <= 0`), returns the last known center.
            - Extrapolates linearly using velocity between `history[-2]` and `history[-1]`.
            - `motion_score = 1 - distance / max_distance`

            **Temporal Penalty**
            - `time_score = 1 - missing_frames / 45`
            """
        )
    with col2:
        st.markdown(
            """
            **HSV Appearance Feature & Similarity**
            - Crops bounding box clipped to frame bounds; `None` if crop is empty.
            - Converts BGR → HSV (`cv2.COLOR_BGR2HSV`).
            - 2D H–S histogram: `bins=[16, 16]`, `ranges=[0, 180, 0, 256]`.
            - Normalized with `cv2.NORM_L1` (`alpha=1`).
            - Correlation similarity rescaled to `[0, 1]`: `(HISTCMP_CORREL + 1) / 2` (`0.5` if missing).
            """
        )

    st.markdown('<div class="section-title">3. Global Assignment & Collision Prevention</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - Frame detections are sorted by descending confidence before ID resolution.
        - Known ByteTrack IDs follow a strict **one-memory-ID-per-frame** rule; duplicates are logged as internal collision events, unmapped, and sent to recovery.
        - Unresolved detections are matched to *available* lost tracks (excluding already visible memory IDs) via `scipy.optimize.linear_sum_assignment`.
        - Cost matrix entries are `1 - score` when `score >= 0.72` and `1e6` otherwise; only pairs with cost `< 1e6` are accepted.
        - Before assigning a recovered memory ID to a new ByteTrack ID, stale ByteTrack aliases are retired via `retire_old_aliases`.
        - Lost tracks missing for more than `45` frames are expired and their aliases are retired.
        """
    )

    st.markdown('<div class="section-title">4. Locked Model & ByteTrack Parameters</div>', unsafe_allow_html=True)
    cfg_df = pd.DataFrame(
        [
            ("Detector Weights", f"{MODEL_PATH} (pretrained, not trained or fine-tuned)"),
            ("Tracker Config", TRACKER_CONFIG),
            ("Detection Confidence", f"{AM_CONF} (both modes)"),
            ("Image Size", f"{BT_IMGSZ}"),
            ("ByteTrack track_high_thresh", "0.25"),
            ("ByteTrack track_low_thresh", "0.1"),
            ("ByteTrack new_track_thresh", "0.25"),
            ("ByteTrack track_buffer", "30"),
            ("ByteTrack match_thresh", "0.8"),
            ("ByteTrack fuse_score", "True"),
            ("MAX_MISSING_FRAMES", str(MAX_MISSING_FRAMES)),
            ("MAX_HISTORY", str(MAX_HISTORY)),
            ("RECOVERY_THRESHOLD", str(RECOVERY_THRESHOLD)),
            ("Weights (motion / appearance / time)", f"{WEIGHT_MOTION} / {WEIGHT_APPEARANCE} / {WEIGHT_TIME}"),
            ("Original Output Codec", "mp4v (with optional H.264 preview copy via FFmpeg)"),
        ],
        columns=["Parameter", "Value"],
    )
    st.dataframe(cfg_df, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="note-box">
            <strong>What Is vs. Is Not Claimed:</strong>
            This application reports exact measured runtime and identity-continuity outputs
            (detections, ByteTrack IDs, Memory IDs, recovery events, collision audits, processing
            time, FPS). Container duration and header frame counts are labeled as <em>estimates</em>
            before full decoding. Standard MOT metrics requiring manual ground truth
            (<strong>IDF1, MOTA, HOTA</strong>) are intentionally omitted.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ================================================================
# SIDEBAR & ROUTING
# ================================================================

def main() -> None:
    init_session_state()

    with st.sidebar:
        st.markdown("### 🎯 TrackMemory Studio")
        st.caption("Category-Aware Adaptive Track Memory")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[PAGE_RUN, PAGE_RESULTS, PAGE_AUDIT, PAGE_METHODOLOGY],
            index=0,
        )

        st.divider()
        selected_mode = st.radio(
            "Tracking Mode",
            options=[MODE_ADAPTIVE, MODE_BYTETRACK],
            index=0,
            help="Both modes use pretrained yolo26n.pt, bytetrack.yaml, and conf=0.01.",
        )

        st.markdown(
            f"""
            <div class="sidebar-card">
                <strong>Locked Parameters</strong><br>
                Model: <code>{MODEL_PATH}</code><br>
                Conf: <code>{BT_CONF}</code><br>
                Weights: <code>{WEIGHT_MOTION} / {WEIGHT_APPEARANCE} / {WEIGHT_TIME}</code><br>
                Threshold: <code>{RECOVERY_THRESHOLD}</code><br>
                Max Missing: <code>{MAX_MISSING_FRAMES}</code> frames<br>
                History: <code>{MAX_HISTORY}</code> points
            </div>
            """,
            unsafe_allow_html=True,
        )

        cuda_status = "CUDA GPU" if torch.cuda.is_available() else "CPU"
        ff_status = "Available" if st.session_state["ffmpeg_available"] else "Unavailable"
        st.markdown(
            f"""
            <div class="sidebar-card">
                <strong>System Status</strong><br>
                Device: <code>{cuda_status}</code><br>
                FFmpeg: <code>{ff_status}</code><br>
                Completed Runs: <code>{len(st.session_state['runs'])}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == PAGE_RUN:
        page_run_tracking(selected_mode)
    elif page == PAGE_RESULTS:
        page_results_dashboard()
    elif page == PAGE_AUDIT:
        page_audit_events()
    else:
        page_methodology()


if __name__ == "__main__":
    main()
