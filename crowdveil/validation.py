"""Input validation for uploads.

Checks: extension, magic bytes (sniffers for the common containers), and ffprobe
validity. Path traversal protection lives in crowdveil.jobs.
"""

from __future__ import annotations

from dataclasses import dataclass

ALLOWED_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".wmv",
    ".flv",
    ".mpg",
    ".mpeg",
    ".m2ts",
    ".ts",
    ".m2t",
    ".3gp",
    ".ogv",
    ".m4v",
    ".mxf",
    ".m4a",
    ".mp4v",
}
# Audio-only formats are rejected (this is a video app)
REJECTED_EXTS = {".mp3", ".wav", ".flac", ".aac", ".ogg", ".opus", ".m4a", ".wma"}

MAGIC_SNIFFERS = [
    # (magic, description)
    (b"\x00\x00\x00\x18ftyp", "mp4"),
    (b"\x00\x00\x00\x20ftyp", "mp4"),
    (b"\x00\x00\x00\x1cftyp", "mp4"),
    (b"\x00\x00\x00\x10ftyp", "mp4"),
    (b"\x00\x00\x00\x24ftyp", "mp4"),
    (b"\x00\x00\x00\x14ftyp", "mp4"),
    (b"\x1a\x45\xdf\xa3", "webm/mkv"),  # EBML
    (b"RIFF", "avi"),  # AVI (checked with second check)
    (b"FLV", "flv"),
    (b"\x01\x04\x2b\x03\x01\x04\x2b\x01", "mxf"),  # MXF/OP-1 UID
]

TS_SIGNATURE = b"\x47\x47\x47\x47"
MXF_UID = b"\x06\x0e\x2b\x34"
WMV_SNIFF = b"\xd1\xb2\xeb\xab\x00\x00\x01\x00"  # ASF header marker


@dataclass
class UploadVerdict:
    ok: bool
    reason: str = ""
    ext: str = ""
    magic_description: str = ""


def sniff_magic(head: bytes) -> tuple[str, bool]:
    """Return (description, ok). Empty head → unknown."""
    if not head:
        return "unknown", False
    if head[:4] == TS_SIGNATURE:
        return "mpeg-ts", True
    # MPEG-TS (.m2ts/.ts) — generic pat
    if b"ID3" in head[:10]:
        return "audio-only", False

    for magic, desc in MAGIC_SNIFFERS:
        if head.startswith(magic):
            if magic == b"RIFF":
                if head[:12][8:12] == b"AVI ":
                    return "avi", True
                return "wav-or-avi", False
            return desc, True

    if head.startswith(MXF_UID):
        return "mxf", True
    if head.startswith(WMV_SNIFF):
        return "wmv/wma", True
    # ftyp with any box size (other than ones above)
    if len(head) >= 8 and head[4:8] == b"ftyp":
        return "mp4/mov", True
    return "unknown", False


def check_extension(filename: str) -> str:
    """Return the file extension (lowercase, with dot) or ''."""
    if not filename:
        return ""
    dot = filename.rfind(".")
    if dot == -1:
        return ""
    return filename[dot:].lower()


def validate_upload_bytes(head: bytes, filename: str) -> UploadVerdict:
    ext = check_extension(filename)
    if ext in REJECTED_EXTS:
        return UploadVerdict(False, f"audio-only or unsupported extension: {ext}", ext)
    if ext not in ALLOWED_EXTS:
        return UploadVerdict(False, f"unsupported extension: {ext or '(none)'}", ext)
    desc, ok = sniff_magic(head)
    if not ok and ext not in {".wmv", ".mxf", ".ts", ".mpg", ".mpeg"}:
        # Some containers (ASF/WMV, TS, 3GP, JPEG-mjpeg HLS) sniff weakly;
        # fall back to extension for those exotic formats.
        return UploadVerdict(False, f"unrecognised file signature (sniffed: {desc})", ext, desc)
    return UploadVerdict(True, "ok", ext, desc)


def validate_ffprobe_output(info: dict | None) -> UploadVerdict:
    if not isinstance(info, dict):
        return UploadVerdict(False, "ffprobe could not parse video")
    streams = info.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        return UploadVerdict(False, "no video stream found (audio-only or corrupt file)")
    return UploadVerdict(True, "ok", "", "ffprobe")


def safe_job_id(value: str) -> str:
    """Ensure the job id looks like a UUID (defense in depth, see jobs.py)."""
    import re

    if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value or ""):
        return value.lower()
    raise ValueError("invalid job_id")
