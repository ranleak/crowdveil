"""Media probing and normalization helpers.

This module is intentionally free of Modal / GPU dependencies so it can be
unit-tested. Only the thin `probe_video()` helper shells out to `ffprobe`.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

FPS_TOLERANCE = 0.05  # "≤ 30 FPS" means <= 30.05


@dataclass
class MediaProbe:
    width: int = 0  # post-rotation effective width
    height: int = 0  # post-rotation effective height
    raw_width: int = 0
    raw_height: int = 0
    rotation_deg: int = 0  # degrees, 0/90/180/270 (normalized)
    fps: float = 0.0  # average fps
    max_fps: float = 0.0
    vfr: bool = False
    duration_sec: float = 0.0
    pixel_format: str = ""
    codec_name: str = ""
    audio_codec: str | None = None
    audio_channels: int = 0
    num_frames: int | None = None
    container_format: str = ""

    @property
    def is_portrait(self) -> bool:
        return self.height > self.width

    @property
    def total_pixels(self) -> int:
        return self.width * self.height


def parse_frame_rate(value: str | None) -> float:
    """Parse an ffprobe frame rate like '30000/1001' (or '30/1') into a float."""
    if not value:
        return 0.0
    value = str(value).strip()
    if "/" in value:
        num, den = value.split("/", 1)
        try:
            num_f, den_f = float(num), float(den)
        except ValueError:
            return 0.0
        if den_f <= 0:
            return 0.0
        return num_f / den_f
    try:
        return float(value)
    except ValueError:
        return 0.0


def rotate_dims(raw_width: int, raw_height: int, rotation_deg: int) -> tuple[int, int]:
    """Return (width, height) after rotation is applied."""
    rot = rotation_deg % 360
    if rot in (90, 270):
        return raw_height, raw_width
    return raw_width, raw_height


def normalize_rotation(deg: float | int | None) -> int:
    """Normalize rotation to 0/90/180/270 (nearest quadrant)."""
    if deg is None:
        return 0
    try:
        d = float(deg)
    except (TypeError, ValueError):
        return 0
    return int(round(d / 90.0) * 90) % 360


def rotate_side_data(side_data: list | dict | None) -> int:
    """Extract rotation in degrees from an ffprobe stream's side_data_list."""
    if not side_data:
        return 0
    entries = side_data if isinstance(side_data, list) else [side_data]
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        rotation = entry.get("rotation")
        if rotation is not None:
            return normalize_rotation(rotation)
        # Older ffprobe variants surface rotation under 'rotate'
        rotate = entry.get("rotate")
        if rotate is not None:
            return normalize_rotation(rotate)
    return 0


def first_video_stream(streams: list[dict]) -> dict | None:
    for s in streams:
        if s.get("codec_type") == "video":
            return s
    return None


def first_audio_stream(streams: list[dict]) -> dict | None:
    for s in streams:
        if s.get("codec_type") == "audio":
            return s
    return None


def parse_ffprobe(data: dict) -> MediaProbe:
    """Build a MediaProbe from `ffprobe -v error -print_format json` output."""
    probe = MediaProbe()
    streams = data.get("streams") or []
    video = first_video_stream(streams) or {}
    audio = first_audio_stream(streams)

    raw_w = int(video.get("width") or 0)
    raw_h = int(video.get("height") or 0)
    rotation = rotate_side_data(video.get("side_data_list"))
    # Also honor top-level rotation (some ffprobe builds place it in format)
    if rotation == 0:
        rotation = rotate_side_data(data.get("format", {}).get("side_data"))

    width, height = rotate_dims(raw_w, raw_h, rotation)
    probe.raw_width = raw_w
    probe.raw_height = raw_h
    probe.rotation_deg = rotation
    probe.width = width
    probe.height = height

    probe.fps = parse_frame_rate(video.get("avg_frame_rate") or video.get("r_frame_rate"))
    probe.max_fps = parse_frame_rate(video.get("max_frame_rate") or video.get("avg_frame_rate"))
    if probe.max_fps <= 0:
        probe.max_fps = probe.fps

    duration = None
    try:
        duration = float((data.get("format") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        duration = None
    if not duration:
        try:
            duration = float(video.get("duration") or 0)
        except (TypeError, ValueError):
            duration = None
    probe.duration_sec = float(duration or 0)
    try:
        probe.num_frames = int(video.get("nb_frames") or video.get("r_frames") or 0) or None
    except (TypeError, ValueError):
        probe.num_frames = None

    probe.pixel_format = video.get("pix_fmt") or ""
    probe.codec_name = video.get("codec_name") or ""
    probe.container_format = (data.get("format") or {}).get("format_name") or ""
    if audio:
        probe.audio_codec = audio.get("codec_name")
        probe.audio_channels = int(audio.get("channels") or 0)

    # VFR detection: average vs max rate differ by > 1% or max != min
    if probe.fps > 0 and probe.max_fps > 0:
        probe.vfr = abs(probe.max_fps - probe.fps) / probe.fps > 0.01

    return probe


def normalize_to_even(value: int) -> int:
    """Round a dimension up to the nearest even number."""
    return value if value % 2 == 0 else value + 1


def normalize_dims(probe: MediaProbe) -> tuple[int, int]:
    """Return even-dimensioned (width, height) with no upscaling (dimensions are only rounded up to 2)."""
    return normalize_to_even(probe.width or 2), normalize_to_even(probe.height or 2)


def probe_video(path: str | Path) -> MediaProbe:
    """Run ffprobe against a video at `path` and return a MediaProbe."""
    path = Path(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, shell=False, timeout=120)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise MediaProbeError(f"ffprobe failed: {exc}") from exc
    if proc.returncode != 0:
        raise MediaProbeError(f"ffprobe could not read video: {proc.stderr.strip()[:400]}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise MediaProbeError("ffprobe returned unparseable output") from exc
    return parse_ffprobe(data)


class MediaProbeError(Exception):
    """Raised when media probing fails."""


def sanitize_filename(name: str) -> str:
    """Safe-ish filename fragment for logs (NOT for paths)."""
    base = Path(str(name or "")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base)
    return base[:128] or "video"
