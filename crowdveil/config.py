"""Runtime configuration for crowdveil.

All values are environment-driven with safe defaults so that the app works
locally with zero configuration. The deploy-time toggle `VERBOSE_LOGGING`
also works through plain environment variables (e.g.
`VERBOSE_LOGGING=1 uv run modal deploy app.py`) — see deploy.sh.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    return default


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    # Limits / retention
    max_upload_mb: int = field(default_factory=lambda: env_int("CROWDVEIL_MAX_UPLOAD_MB", 512))
    max_duration_sec: int = field(default_factory=lambda: env_int("CROWDVEIL_MAX_DURATION_SEC", 3600))
    max_width: int = field(default_factory=lambda: env_int("CROWDVEIL_MAX_WIDTH", 8192))
    max_height: int = field(default_factory=lambda: env_int("CROWDVEIL_MAX_HEIGHT", 8192))
    max_jobs: int = field(default_factory=lambda: env_int("CROWDVEIL_MAX_JOBS", 50))
    ttl_hours: int = field(default_factory=lambda: env_int("CROWDVEIL_TTL_HOURS", 6))

    # Face pipeline
    cut_delta_threshold: float = field(default_factory=lambda: env_float("CROWDVEIL_CUT_DELTA_THRESHOLD", 0.25))
    track_iou_threshold: float = field(default_factory=lambda: env_float("CROWDVEIL_TRACK_IOU_THRESHOLD", 0.3))
    gap_frames: int = field(default_factory=lambda: env_int("CROWDVEIL_GAP_FRAMES", 6))
    low_confidence_threshold: float = field(
        default_factory=lambda: env_float("CROWDVEIL_LOW_CONFIDENCE_THRESHOLD", 0.45)
    )
    cluster_sim_threshold: float = field(default_factory=lambda: env_float("CROWDVEIL_CLUSTER_SIM_THRESHOLD", 0.55))
    face_pad_frac: float = field(default_factory=lambda: env_float("CROWDVEIL_FACE_PAD_FRAC", 0.20))
    embed_keyframes: int = field(default_factory=lambda: env_int("CROWDVEIL_EMBED_KEYFRAMES", 4))
    blur_style_default: str = field(default_factory=lambda: os.environ.get("CROWDVEIL_BLUR_STYLE_DEFAULT", "gaussian"))
    min_face_px: int = field(default_factory=lambda: env_int("CROWDVEIL_MIN_FACE_PX", 8))

    # Logging
    verbose_logging: bool = field(default_factory=lambda: env_bool("VERBOSE_LOGGING", False))

    # API auth
    api_key: str = field(default_factory=lambda: os.environ.get("CROWDVEIL_API_KEY", ""))


def get_config() -> Config:
    return Config()
