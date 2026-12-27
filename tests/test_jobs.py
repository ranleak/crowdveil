import pytest

from crowdveil.jobs import (
    STATUS_QUEUED,
    JobError,
    assert_safe_job_id,
    cleanup_job,
    cleanup_stale_jobs,
    job_dir,
    load_job,
    load_progress,
    new_job,
    save_job,
    set_status,
    write_progress,
)

UUID_A = "123e4567-e89b-12d3-a456-426614174000"


def test_assert_safe_job_id():
    assert assert_safe_job_id(UUID_A) == UUID_A
    with pytest.raises(JobError):
        assert_safe_job_id("../evil")


def test_job_roundtrip(tmp_path):
    job = new_job(UUID_A, "clip.mp4", 1024)
    assert job["status"] == STATUS_QUEUED
    save_job(tmp_path, job)
    loaded = load_job(tmp_path, UUID_A)
    assert loaded["job_id"] == UUID_A
    assert loaded["input"]["filename"] == "clip.mp4"


def test_status_and_progress(tmp_path):
    job = new_job(UUID_A, "clip.mp4", 1024)
    save_job(tmp_path, job)
    set_status(tmp_path, job, "discovered")
    loaded = load_job(tmp_path, UUID_A)
    assert loaded["status"] == "discovered"
    write_progress(tmp_path, UUID_A, phase="discover", percent=42, note="working")
    prog = load_progress(tmp_path, UUID_A)
    assert prog["percent"] == 42
    assert prog["phase"] == "discover"


def test_cleanup_job(tmp_path):
    job = new_job(UUID_A, "clip.mp4", 1024)
    save_job(tmp_path, job)
    d = job_dir(tmp_path, UUID_A)
    assert d.exists()
    assert cleanup_job(tmp_path, UUID_A) is True
    assert not d.exists()


def test_cleanup_stale_jobs(tmp_path):
    import time

    stale = tmp_path / "123e4567-e89b-12d3-a456-426614174000"
    fresh = tmp_path / "234e4567-e89b-12d3-a456-426614174000"
    stale.mkdir()
    fresh.mkdir()
    old_mtime = time.time() - 10 * 3600
    import os

    os.utime(stale, (old_mtime, old_mtime))
    deleted = cleanup_stale_jobs(tmp_path, ttl_hours=6)
    assert "123e4567-e89b-12d3-a456-426614174000" in deleted
    assert "234e4567-e89b-12d3-a456-426614174000" not in deleted
