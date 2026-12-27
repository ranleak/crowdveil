"""crowdveil — Modal entry point.

Two Modal functions + one web ASGI function share a Volume store:
- Web: CPU FastAPI app (uploads, orchestration, streaming)
- GPU: phase 1 (face discovery / identity clustering) + phase 2 (blur + encode)

Deploy-time verbose toggle: `VERBOSE_LOGGING=1 uv run modal deploy app.py`
(or `uv run modal deploy app.py --verbose` in deploy.sh — both work). The flag
is baked into the container env at deploy time via os.environ read in this
module at import / deploy time (Modal env baking).
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

from crowdveil.config import get_config

# ---------------------------------------------------------------------------
# Config / images
# ---------------------------------------------------------------------------

APP_NAME = "crowdveil"
VOLUME_NAME = "crowdveil-data"
REPO_DIR = Path(__file__).parent

VERBOSE_LOGGING = os.environ.get("VERBOSE_LOGGING", "").strip().lower() in {"1", "true", "yes", "on"}

# Pass the verbose toggle through to both containers by reading it at deploy time
_BAKED_ENV = {"VERBOSE_LOGGING": "1" if VERBOSE_LOGGING else "0"}

# Optional API key: when CROWDVEIL_API_KEY is set in the deploy environment,
# it becomes a Modal secret (mounted into the web container at deploy time).
_AUTH_SECRET = None
_api_key_env = os.environ.get("CROWDVEIL_API_KEY", "").strip()
if _api_key_env:
    _AUTH_SECRET = modal.Secret.from_dict({"CROWDVEIL_API_KEY": _api_key_env})

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _image(*, for_gpu: bool):
    groups = ["ml"] if for_gpu else None
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg")
        .uv_sync(groups=groups, extra_options="--no-dev")
        .add_local_python_source("crowdveil")
    )
    if for_gpu:
        # Bake model weights into the image (no runtime downloads on cold start)
        img = img.run_commands(
            "mkdir -p /models",
            "curl -fsSL -o /models/face_detection_yunet.onnx "
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "test -s /models/face_detection_yunet.onnx",
            "curl -fsSL -o /models/facenet-20180402-114759-vggface2.pt "
            "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
            "test -s /models/facenet-20180402-114759-vggface2.pt",
        )
    if not for_gpu:
        img = img.add_local_dir("web", remote_path="/app/web")
    return img


WEB_IMAGE = _image(for_gpu=False)
GPU_IMAGE = _image(for_gpu=True)

app = modal.App(APP_NAME)

# ---------------------------------------------------------------------------
# Web (CPU) — serves the FastAPI app, streams jobs to/from the Volume
# ---------------------------------------------------------------------------


@app.function(
    image=WEB_IMAGE,
    volumes={"/data": volume},
    timeout=60 * 10,
    memory=2048,
    cpu=1.0,
    env=_BAKED_ENV,
    secrets=([_AUTH_SECRET] if _AUTH_SECRET else []),
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web_app():
    """CPU web app: uploads, polling, thumbnails, output streaming."""
    import sys

    sys.path.insert(0, "/")

    from crowdveil.web import create_app

    config = get_config()

    class ModalRunner:
        def phase1_spawn(self, job_id: str) -> None:
            phase1_discover.spawn(job_id)

        def phase2_spawn(self, job_id: str, selection: dict) -> None:
            phase2_blur.spawn(job_id, selection)

    app_web = create_app("/data", config, runner=ModalRunner(), web_static_dir="/app/web")
    return app_web


# ---------------------------------------------------------------------------
# GPU Phase 1 — discover faces / tracklets / identities
# ---------------------------------------------------------------------------


@app.function(
    image=GPU_IMAGE,
    gpu="L4",
    volumes={"/data": volume},
    timeout=60 * 30,
    memory=16 * 1024,
    cpu=4.0,
    env=_BAKED_ENV,
)
def phase1_discover(job_id: str) -> dict:
    from pathlib import Path

    from crowdveil.jobs import (
        STATUS_DISCOVERED,
        STATUS_DISCOVERING,
        STATUS_FAILED,
        STATUS_NO_FACES,
        assert_safe_job_id,
        load_job,
        set_status,
        write_progress,
    )
    from crowdveil.logging_utils import configure_logging, error, get_logger, info
    from crowdveil.media import probe_video
    from crowdveil.models import EmbeddingModel, YuNetDetector
    from crowdveil.pipeline import discover

    configure_logging()
    get_logger()

    assert_safe_job_id(job_id)
    job_dir = Path("/data") / job_id

    job = load_job(Path("/data"), job_id)
    if job is None:
        raise ValueError("job not found")

    input_path = job_dir / (job.get("input", {}).get("path", "")).split("/")[-1]
    if not str(input_path).startswith("/data"):
        input_path = job_dir / (job.get("input", {}).get("path", "")).split("/")[-1]

    cfg = get_config()

    try:
        set_status(Path("/data"), job, STATUS_DISCOVERING)

        detector = YuNetDetector("/models/face_detection_yunet.onnx")
        embedder = EmbeddingModel("/models/facenet-20180402-114759-vggface2.pt", device="cuda")

        def progress(pct: int, note: str):
            try:
                write_progress(Path("/data"), job_id, phase="discover", percent=pct, note=note)
            except Exception:  # noqa: BLE001
                pass

        probe = probe_video(input_path)
        info(
            "probe complete",
            job_id=job_id,
            width=probe.width,
            height=probe.height,
            rotation=probe.rotation_deg,
            fps=probe.fps,
            vfr=probe.vfr,
            codec=probe.codec_name,
        )

        result = discover(
            input_path, job_dir, cfg, job, detector=detector, embedder=embedder, probe=probe, progress_cb=progress
        )

        # enrich job + persist
        entities = result.get("entities") or []
        job["probe"] = result.get("probe")
        job["tracklets"] = result.get("tracklets") or []
        job["entities"] = entities
        job["unmatched"] = result.get("unmatched") or []
        job["frame_count"] = result.get("frame_count")
        job["shots"] = result.get("shots") or []
        job["elapsed_sec"] = result.get("elapsed_sec")

        if not entities and not result.get("unmatched"):
            set_status(Path("/data"), job, STATUS_NO_FACES, failure_reason="0 faces detected")
            info("no faces detected", job_id=job_id)
            return {"status": STATUS_NO_FACES, "job_id": job_id}

        set_status(Path("/data"), job, STATUS_DISCOVERED)
        info(
            "phase1 complete",
            job_id=job_id,
            entities=len(entities),
            unmatched=len(result.get("unmatched") or []),
            elapsed_sec=result.get("elapsed_sec"),
        )
        return {"status": STATUS_DISCOVERED, "job_id": job_id, "entities": len(entities)}

    except Exception as exc:  # noqa: BLE001
        error("phase1 failed", job_id=job_id, detail=str(exc))
        job = load_job(Path("/data"), job_id) or job
        job["failure_reason"] = str(exc)[:500]
        set_status(Path("/data"), job, STATUS_FAILED, failure_reason=str(exc)[:500])
        raise


# ---------------------------------------------------------------------------
# GPU Phase 2 — blur + encode
# ---------------------------------------------------------------------------


@app.function(
    image=GPU_IMAGE,
    gpu="L4",
    volumes={"/data": volume},
    timeout=60 * 45,
    memory=16 * 1024,
    cpu=4.0,
    env=_BAKED_ENV,
)
def phase2_blur(job_id: str, selection: dict) -> dict:
    from pathlib import Path

    from crowdveil.jobs import (
        STATUS_COMPLETED,
        STATUS_ENCODING,
        STATUS_FAILED,
        assert_safe_job_id,
        load_job,
        save_job,
        set_status,
        write_progress,
    )
    from crowdveil.logging_utils import configure_logging, error, get_logger, info
    from crowdveil.media import MediaProbe, probe_video
    from crowdveil.pipeline import blur_and_encode, load_tracks_json

    configure_logging()
    get_logger()

    assert_safe_job_id(job_id)
    job_dir = Path("/data") / job_id

    job = load_job(Path("/data"), job_id)
    if job is None:
        raise ValueError("job not found")

    cfg = get_config()
    input_path = job_dir / (job.get("input", {}).get("path", "")).split("/")[-1]
    tracks_path = job_dir / "tracks.json"

    try:
        set_status(Path("/data"), job, STATUS_ENCODING)

        probe_dict = job.get("probe") or {}
        probe = (
            MediaProbe(**{k: v for k, v in probe_dict.items() if k in MediaProbe.__dataclass_fields__})
            if probe_dict
            else probe_video(input_path)
        )

        tracks = load_tracks_json(tracks_path)
        blur_ids = selection.get("blur_tracklet_ids") or []
        blur_style = selection.get("blur_style") or cfg.blur_style_default

        def progress(pct: int, note: str):
            try:
                write_progress(Path("/data"), job_id, phase="encode", percent=pct, note=note)
            except Exception:  # noqa: BLE001
                pass

        result = blur_and_encode(
            input_path,
            job_dir / "output.mp4",
            tracks,
            blur_ids,
            probe=probe,
            cfg=cfg,
            blur_style=blur_style,
            progress_cb=progress,
        )

        job["output"] = {
            "output_path": "output.mp4",
            "encoder": result.get("encoder"),
            "video_codec": result.get("video_codec"),
            "audio_mode": result.get("audio_mode"),
            "width": result.get("width"),
            "height": result.get("height"),
            "fps": result.get("fps"),
            "frames_written": result.get("frames_written"),
            "elapsed_sec": result.get("elapsed_sec"),
        }
        job["status"] = STATUS_COMPLETED
        jobs_reload = load_job(Path("/data"), job_id)  # squeeze any concurrent updates
        if jobs_reload:
            job["output"] = jobs_reload.get("output") or job["output"]
        save_job(Path("/data"), job)
        write_progress(Path("/data"), job_id, phase="encode", percent=100, note="completed")
        info(
            "phase2 complete", job_id=job_id, frames=result.get("frames_written"), elapsed_sec=result.get("elapsed_sec")
        )
        return {"status": STATUS_COMPLETED, "job_id": job_id}

    except Exception as exc:  # noqa: BLE001
        error("phase2 failed", job_id=job_id, detail=str(exc))
        job = load_job(Path("/data"), job_id) or job
        set_status(Path("/data"), job, STATUS_FAILED, failure_reason=str(exc)[:500])
        raise


# ---------------------------------------------------------------------------
# Cleanup — delete stale jobs (TTL) via cron
# ---------------------------------------------------------------------------


@app.function(
    image=WEB_IMAGE,
    volumes={"/data": volume},
    schedule=modal.Cron("17 * * * *"),
    memory=1024,
    cpu=0.5,
    env=_BAKED_ENV,
)
def cleanup_stale_jobs() -> dict:
    """Hourly purge of job dirs older than TTL_HOURS."""
    from pathlib import Path

    from crowdveil.jobs import cleanup_stale_jobs as _cleanup

    cfg = get_config()
    deleted = _cleanup(Path("/data"), cfg.ttl_hours)
    return {"status": "ok", "deleted": deleted, "count": len(deleted)}
