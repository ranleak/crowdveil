"""Exact H.264 vs AV1 decision matrix (post-rotation dims + fps)."""

from crowdveil.codec import decide_codec, is_leq_30fps, is_leq_1080p, normalize_to_even
from crowdveil.media import normalize_rotation, rotate_dims


def test_1080_at_2997():
    d = decide_codec(1920, 1080, 29.97)
    assert d.video_codec == "h264"
    assert d.hw_encoder == "h264_nvenc"
    assert d.cpu_encoder == "libx264"


def test_1080_at_30_exact():
    d = decide_codec(1920, 1080, 30.0)
    assert d.video_codec == "h264"


def test_1080_portrait_30fps():
    """1080x1920 portrait @30fps — min<=1080 AND max<=1920 AND total<=2.07M → H.264"""
    d = decide_codec(1080, 1920, 30.0)
    assert d.video_codec == "h264"


def test_1080_at_60fps():
    d = decide_codec(1920, 1080, 60.0)
    assert d.video_codec == "av1"
    assert d.hw_encoder == "av1_nvenc"
    assert d.cpu_encoder == "libsvtav1"


def test_4k_at_24fps():
    d = decide_codec(3840, 2160, 24.0)
    assert d.video_codec == "av1"


def test_rotated_4k_device_case():
    """Raw 2160x3840 with rotation=90 → effective 3840x2160 → AV1 (not H.264)"""
    raw_w, raw_h, rot = 2160, 3840, 90
    dims = rotate_dims(raw_w, raw_h, rot)
    assert dims == (3840, 2160)
    d = decide_codec(*dims, 60.0)
    assert d.video_codec == "av1"


def test_odd_dims_helper():
    assert normalize_to_even(1081) == 1082
    assert normalize_to_even(1080) == 1080
    assert normalize_to_even(1) == 2


def test_1080p_helper_boundaries():
    assert is_leq_1080p(1920, 1080) is True
    assert is_leq_1080p(1080, 1920) is True
    assert is_leq_1080p(3840, 2160) is False
    assert is_leq_1080p(1920, 1081) is False  # min side over 1080
    assert is_leq_1080p(0, 0) is False


def test_30fps_helper_boundaries():
    assert is_leq_30fps(29.97) is True
    assert is_leq_30fps(30.05) is True
    assert is_leq_30fps(30.06) is False
    assert is_leq_30fps(31.0) is False
    assert is_leq_30fps(60.0) is False


def test_tiny_1080p_input():
    d = decide_codec(320, 180, 24.0)
    assert d.video_codec == "h264"


def test_rotation_normalization():
    assert normalize_rotation(90) == 90
    assert normalize_rotation(-90) == 270
    assert normalize_rotation(180.0) == 180
    assert normalize_rotation(270) == 270
    assert normalize_rotation(None) == 0
