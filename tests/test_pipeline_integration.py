"""End-to-end-ish tests of pipeline discover() on a synthetic video with fake models.

No real YuNet / FaceNet: `detector` and `embedder` are stubs passed in, so the
full phase-1 flow (decode → cut scan → shot-aware track → embed keyframes →
cluster → thumbs → tracks.json) runs without GPU hardware.
"""

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")

from crowdveil.media import MediaProbe  # noqa: E402
from crowdveil.pipeline import discover, load_tracks_json  # noqa: E402


def _fake_probe() -> MediaProbe:
    # synthetic video: 60 frames, 160x120, 30fps, no audio
    return MediaProbe(
        width=160,
        height=120,
        raw_width=160,
        raw_height=120,
        rotation_deg=0,
        fps=30.0,
        max_fps=30.0,
        vfr=False,
        duration_sec=2.0,
        pixel_format="yuv420p",
        codec_name="mpeg4",
        audio_codec=None,
        audio_channels=0,
        num_frames=60,
        container_format="mov,mp4,m4a,3gp,3gp2,mj2",
    )


def _make_two_shot_video(path: Path, frames: int = 60, w: int = 160, h: int = 120, cut_at: int = 30) -> None:
    _rng_unused = np.random.default_rng(7)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=30)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    for i in range(frames):
        # half of the video is dark, half is bright — a guaranteed cut,
        # with no intra-half noise so the histogram delta stays clean
        base = np.full((h, w, 3), 20, dtype=np.uint8) if i < cut_at else np.full((h, w, 3), 230, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(base, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


class FakeDetector:
    def detect(self, img):
        # one static face near the top-left of every frame
        return [{"box": (10, 10, 40, 50), "confidence": 0.9}]


class FakeEmbedder:
    def embed(self, crops):
        # stable embedding for every crop — all tracklets cluster into one identity
        return [np.ones(32).tolist() for _ in crops]


class CfgStub:
    cut_delta_threshold = 0.25
    track_iou_threshold = 0.3
    gap_frames = 6
    low_confidence_threshold = 0.45
    cluster_sim_threshold = 0.55
    face_pad_frac = 0.20
    embed_keyframes = 2


def test_discover_keeps_tracklets_across_shot_boundary(tmp_path):
    video = tmp_path / "two_shot.mp4"
    _make_two_shot_video(video)
    data_dir = tmp_path / "job"
    data_dir.mkdir()

    result = discover(
        video,
        data_dir,
        CfgStub(),
        {"job_id": "test"},
        detector=FakeDetector(),
        embedder=FakeEmbedder(),
        probe=_fake_probe(),
    )

    assert result["frame_count"] == 60
    assert len(result["entities"]) >= 1
    # both shots' tracklets must survive in tracks.json (shot boundary must not drop them)
    tracklets = load_tracks_json(data_dir / "tracks.json")
    shots = sorted({t["shot_index"] for t in tracklets})
    assert shots == [0, 1], f"expected tracklets from both shots, got {shots}"

    # the tracklet of shot 1 must not have detections in shot 0
    shot1_tracklets = [t for t in tracklets if t["shot_index"] == 1]
    assert all(d[0] >= 30 for t in shot1_tracklets for d in t["detections"])


def test_discover_thumb_colors_roundtrip(tmp_path):
    video = tmp_path / "two_shot.mp4"
    _make_two_shot_video(video)
    data_dir = tmp_path / "job"
    data_dir.mkdir()

    discover(
        video,
        data_dir,
        CfgStub(),
        {"job_id": "test"},
        detector=FakeDetector(),
        embedder=FakeEmbedder(),
        probe=_fake_probe(),
    )

    # thumbs must be written and readable as JPEG
    thumb_root = data_dir / "thumbs"
    thumbs = list(thumb_root.rglob("*.jpg"))
    assert thumbs, "expected thumbnails under thumbs/"

    import cv2

    for t in thumbs:
        loaded = cv2.imread(str(t))
        assert loaded is not None and loaded.size > 0
        # FakeDetector crops a 40x50 region; padded crop should be valid dims
        assert loaded.shape[0] >= 1 and loaded.shape[1] >= 1
