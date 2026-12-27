"""Job metadata store (lives on the Modal Volume).

Every job is isolated under `/{job_id}/` on the volume:

- `job.json`        — authoritative metadata + status + entities (single JSON doc)
- `progress.json`   — lightweight live progress snapshot for polling/SSE
- `input.*`         — the uploaded video
- `thumbs/`         — thumbnail crops per identity
- `tracks.json`     — per-frame tracklet boxes + identity assignment
- `output.mp4`      — final encoded output

Path safety: job_id is constrained to an unguessable UUID; all volume paths
are derived from it and never from user input.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_VERSION = 1
JOB_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

STATUS_QUEUED = "queued"
STATUS_PROBING = "probing"
STATUS_DISCOVERING = "discovering"
STATUS_DISCOVERED = "discovered"
STATUS_SELECT = "selected"
STATUS_ENCODING = "encoding"
STATUS_COMPLETED = "completed"
STATUS_NO_FACES = "no_faces"
STATUS_FAILED = "failed"

TERMINAL_STATUSES = {STATUS_COMPLETED, STATUS_NO_FACES, STATUS_FAILED}


class JobError(Exception):
    pass


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def assert_safe_job_id(job_id: str) -> str:
    """Reject path traversal / malformed ids."""
    if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
        raise JobError("invalid job_id (expected a hyphenated UUID)")
    return job_id


def job_dir(data_root: str | Path, job_id: str) -> Path:
    assert_safe_job_id(job_id)
    return Path(data_root) / job_id


def job_file(data_root: str | Path, job_id: str) -> Path:
    assert_safe_job_id(job_id)
    return Path(data_root) / job_id / "job.json"


def tracks_file(data_root: str | Path, job_id: str) -> Path:
    assert_safe_job_id(job_id)
    return Path(data_root) / job_id / "tracks.json"


def progress_file(data_root: str | Path, job_id: str) -> Path:
    assert_safe_job_id(job_id)
    return Path(data_root) / job_id / "progress.json"


def thumbs_dir(data_root: str | Path, job_id: str) -> Path:
    assert_safe_job_id(job_id)
    return Path(data_root) / job_id / "thumbs"


def output_file(data_root: str | Path, job_id: str) -> Path:
    assert_safe_job_id(job_id)
    return Path(data_root) / job_id / "output.mp4"


def new_job(job_id: str, filename: str, size_bytes: int) -> dict:
    assert_safe_job_id(job_id)
    return {
        "schema": SCHEMA_VERSION,
        "job_id": job_id,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "status": STATUS_QUEUED,
        "failure_reason": None,
        "input": {
            "filename": filename,
            "bytes": size_bytes,
        },
        "probe": None,
        "entities": [],
        "tracklets": [],
        "progress": None,
        "output": None,
        "selection": None,
    }


def load_job(data_root: str | Path, job_id: str) -> dict | None:
    f = job_file(data_root, job_id)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def save_job(data_root: str | Path, job: dict) -> None:
    assert_safe_job_id(job["job_id"])
    f = job_file(data_root, job["job_id"])
    f.parent.mkdir(parents=True, exist_ok=True)
    job["updated_at"] = now_iso()
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=2))
    tmp.replace(f)


def set_status(data_root: str | Path, job: dict, status: str, **extra) -> dict:
    job["status"] = status
    job["updated_at"] = now_iso()
    for k, v in extra.items():
        job[k] = v
    save_job(data_root, job)
    return job


def write_progress(data_root: str | Path, job_id: str, *, phase: str, percent: int, note: str = "") -> None:
    assert_safe_job_id(job_id)
    f = progress_file(data_root, job_id)
    f.parent.mkdir(parents=True, exist_ok=True)
    payload = {"phase": phase, "percent": max(0, min(100, int(percent))), "note": note, "updated_at": now_iso()}
    f.write_text(json.dumps(payload))


def load_progress(data_root: str | Path, job_id: str) -> dict | None:
    f = progress_file(data_root, job_id)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def cleanup_job(data_root: str | Path, job_id: str) -> bool:
    """Delete the job directory recursively. Returns True if a job was removed."""
    d = job_dir(data_root, job_id)
    if not d.exists():
        return False
    import shutil

    shutil.rmtree(d)
    return True


def cleanup_stale_jobs(data_root: str | Path, ttl_hours: int, now: datetime | None = None) -> list[str]:
    """Delete all job dirs older than `ttl_hours` from the volume. Returns deleted ids."""
    from datetime import timedelta

    assert_safe_str(str(data_root))
    now = now or datetime.now(UTC)
    deleted: list[str] = []
    root = Path(data_root)
    if not root.exists():
        return deleted
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        try:
            assert_safe_job_id(entry.name)
        except JobError:
            continue
        mtime = datetime.fromtimestamp(entry.stat().st_mtime, tz=UTC)
        if now - mtime > timedelta(hours=ttl_hours):
            import shutil

            shutil.rmtree(entry)
            deleted.append(entry.name)
    return deleted


def assert_safe_str(value: str) -> str:
    if ".." in value.split("/"):
        raise JobError("path traversal not allowed")
    return value
