from crowdveil.media import (
    normalize_rotation,
    normalize_to_even,
    parse_ffprobe,
    parse_frame_rate,
    rotate_dims,
)


def test_parse_frame_rate_fractions():
    assert round(parse_frame_rate("30000/1001"), 3) == 29.97
    assert parse_frame_rate("30/1") == 30.0
    assert parse_frame_rate("90/1") == 90.0


def test_parse_frame_rate_garbage():
    assert parse_frame_rate("garbage") == 0.0
    assert parse_frame_rate(None) == 0.0
    assert parse_frame_rate("") == 0.0


def test_rotate_dims():
    assert rotate_dims(1080, 1920, 90) == (1920, 1080)
    assert rotate_dims(1080, 1920, 270) == (1920, 1080)
    assert rotate_dims(1920, 1080, 0) == (1920, 1080)
    assert rotate_dims(1920, 1080, 180) == (1920, 1080)


def test_normalize_rotation():
    assert normalize_rotation(91) == 90
    assert normalize_rotation(-90) == 270
    assert normalize_rotation(181) == 180


def test_parse_ffprobe_portrait_rotated():
    """Phone-style portrait video: raw landscape + rotation=90."""
    data = {
        "format": {"duration": "12.5", "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "pix_fmt": "yuv420p",
                "avg_frame_rate": "30000/1001",
                "max_frame_rate": "30000/1001",
                "nb_frames": "375",
                "side_data_list": [{"side_data_type": "Display Matrix", "rotation": 90}],
            },
            {"codec_type": "audio", "codec_name": "aac", "channels": 2},
        ],
    }
    probe = parse_ffprobe(data)
    assert probe.raw_width == 1920 and probe.raw_height == 1080
    assert probe.width == 1080 and probe.height == 1920
    assert probe.rotation_deg == 90
    assert probe.pixel_format == "yuv420p"
    assert probe.codec_name == "h264"
    assert probe.audio_codec == "aac"


def test_parse_ffprobe_no_rotation_no_audio():
    data = {
        "format": {"duration": "4.0"},
        "streams": [
            {"codec_type": "video", "codec_name": "hevc", "width": 800, "height": 600, "avg_frame_rate": "30/1"}
        ],
    }
    probe = parse_ffprobe(data)
    assert probe.rotation_deg == 0
    assert probe.width == 800 and probe.height == 600
    assert probe.audio_codec is None


def test_normalize_to_even():
    assert normalize_to_even(1919) == 1920
    assert normalize_to_even(3840) == 3840
