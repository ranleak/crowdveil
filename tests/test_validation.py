from crowdveil.jobs import JobError, assert_safe_job_id
from crowdveil.validation import check_extension, sniff_magic, validate_ffprobe_output, validate_upload_bytes


def test_extension_check():
    assert check_extension("my-video.mp4") == ".mp4"
    assert check_extension("Video.MOV") == ".mov"
    assert check_extension("no_extension") == ""


def test_magic_sniffer_mp4():
    head = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom" + b"\x00" * 96
    desc, ok = sniff_magic(head)
    assert ok and desc == "mp4"


def test_magic_sniffer_mkv():
    head = b"\x1a\x45\xdf\xa3" + b"\x00" * 96
    desc, ok = sniff_magic(head)
    assert ok


def test_magic_sniffer_wav_is_not_avi():
    head = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVEfmt " + b"\x00" * 64
    desc, ok = sniff_magic(head)
    assert not ok


def test_validate_upload_mp4():
    head = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom\x00\x00\x00\x00" + b"\x00" * 96
    v = validate_upload_bytes(head, "clip.mp4")
    assert v.ok, v.reason


def test_validate_upload_audio_only_rejected():
    v = validate_upload_bytes(b"\x00\x00\x00\x18ftypisom", "song.mp3")
    assert not v.ok


def test_validate_upload_unknown_extension():
    v = validate_upload_bytes(b"\x00\x00\x00\x18ftypisom", "clip.xyz")
    assert not v.ok


def test_traversal_rejected():
    for bad in ["../foo", "foo/../../bar", "..", "/etc/passwd", "not-a-uuid"]:
        try:
            assert_safe_job_id(bad)
            raise AssertionError(f"expected rejection of {bad!r}")
        except JobError:
            pass


def test_traversal_valid_uuid_passes():
    assert assert_safe_job_id("123e4567-e89b-12d3-a456-426614174000") == "123e4567-e89b-12d3-a456-426614174000"


def test_ffprobe_validation_requires_video_stream():
    v = validate_ffprobe_output({"streams": [{"codec_type": "audio", "codec_name": "aac"}]})
    assert not v.ok
    v = validate_ffprobe_output({"streams": [{"codec_type": "video", "codec_name": "h264"}]})
    assert v.ok
