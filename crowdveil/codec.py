"""Output codec decision matrix (H.264 vs AV1).

Exact rules (applied to POST-rotation dimensions):
- ≤ 1080p AND ≤ 30 FPS  → H.264 MP4 (yuv420p), +faststart
- > 1080p OR > 30 FPS  → AV1 MP4 (yuv420p), +faststart
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MAX_WIDTH_1080P = 1920
MAX_SHORT_SIDE_1080P = 1080
MAX_TOTAL_PIXELS_1080P = 1920 * 1080
FPS_THRESHOLD = 30.05  # 29.97 (30000/1001) counts as ≤ 30 FPS


@dataclass(frozen=True)
class CodecDecision:
    container: Literal["mp4"]
    video_codec: Literal["h264", "av1"]
    hw_encoder: str  # preferred hardware encoder name (nvenc family)
    cpu_encoder: str  # fallback software encoder (libx264 / libsvtav1)
    audio_mode: Literal["copy", "transcode_aac"]
    reason: str
    width: int
    height: int
    fps: float

    def __str__(self) -> str:  # pragma: no cover - display helper
        return (
            f"{self.video_codec.upper()} MP4 ({self.width}x{self.height}@{self.fps}fps)"
            f" via {self.hw_encoder} -> {self.cpu_encoder} fallback"
        )


def is_leq_1080p(width: int, height: int) -> bool:
    """≤ 1080p: min(w,h) <= 1080 AND max(w,h) <= 1920 AND total <= 1920*1080."""
    if width <= 0 or height <= 0:
        return False
    lo, hi = (width, height) if width < height else (height, width)
    total = width * height
    return lo <= MAX_SHORT_SIDE_1080P and hi <= MAX_WIDTH_1080P and total <= MAX_TOTAL_PIXELS_1080P


def is_leq_30fps(fps: float) -> bool:
    """≤ 30 FPS with tolerance: <= 30.05 (so NTSC 29.97 stays ≤ 30)."""
    return fps <= FPS_THRESHOLD


def decide_codec(width: int, height: int, fps: float, fps_max_hint: float | None = None) -> CodecDecision:
    """Return the output plan for the FINAL (post-rotation, even-dimensioned) metrics."""
    eff_fps = max(fps, fps_max_hint or 0.0)
    if is_leq_1080p(width, height) and is_leq_30fps(eff_fps):
        return CodecDecision(
            container="mp4",
            video_codec="h264",
            hw_encoder="h264_nvenc",
            cpu_encoder="libx264",
            audio_mode="copy",  # may be transcoded to aac when input audio is not MP4-compatible
            reason=f"≤1080p ({width}x{height}) AND ≤30 FPS ({eff_fps:.3f}) → H.264",
            width=width,
            height=height,
            fps=eff_fps,
        )
    return CodecDecision(
        container="mp4",
        video_codec="av1",
        hw_encoder="av1_nvenc",
        cpu_encoder="libsvtav1",
        audio_mode="copy",
        reason=f">1080p ({width}x{height} frames exceeds 1080p) OR >30 FPS ({eff_fps:.3f}) → AV1"
        if not is_leq_1080p(width, height)
        else f">30 FPS ({eff_fps:.3f}) → AV1",
        width=width,
        height=height,
        fps=eff_fps,
    )


def normalize_to_even(value: int) -> int:
    return value if value % 2 == 0 else value + 1
