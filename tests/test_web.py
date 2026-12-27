"""Smoke tests for the FastAPI web app (no GPU required — fake runner)."""

import pytest
from fastapi.testclient import TestClient

from crowdveil.config import get_config
from crowdveil.web import create_app


class FakeRunner:
    def __init__(self):
        self.phase1 = []
        self.phase2 = []

    def phase1_spawn(self, job_id):
        self.phase1.append(job_id)

    def phase2_spawn(self, job_id, selection):
        self.phase2.append((job_id, selection))


@pytest.fixture
def app_client(tmp_path):
    cfg = get_config()
    runner = FakeRunner()
    app = create_app(tmp_path, cfg, runner=runner, web_static_dir="web")
    client = TestClient(app)
    return client, runner, tmp_path


def _mp4_bytes(size=4096):
    head = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isom"
    return head + b"\x00" * (size - len(head))


def test_health(app_client):
    client, runner, _ = app_client
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_upload_and_status(app_client):
    client, runner, _ = app_client
    r = client.post("/api/jobs", files={"file": ("clip.mp4", _mp4_bytes(), "video/mp4")})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert runner.phase1 == [job_id]
    r = client.get(f"/api/jobs/{job_id}")
    assert r.status_code == 200
    assert r.json()["job_id"] == job_id
    assert r.json()["status"] == "discovering"


def test_upload_bad_extension_rejected(app_client):
    client, runner, _ = app_client
    r = client.post("/api/jobs", files={"file": ("evil.bin.xyz", b"\x00" * 128, "application/octet-stream")})
    assert r.status_code == 400


def test_traversal_rejected(app_client):
    client, runner, _ = app_client
    r = client.get("/api/jobs/..%2F..%2Fetc%2Fpasswd")
    # route won't match the UUID constraint → 404 (never file access)
    assert r.status_code in (404, 422)
    r = client.get("/api/jobs/not-a-uuid")
    assert r.status_code == 404


def test_output_not_ready_returns_409(app_client, tmp_path):
    client, runner, _ = app_client
    job_id = "123e4567-e89b-12d3-a456-426614174000"
    from crowdveil import jobs as jobs_module

    job = jobs_module.new_job(job_id, "clip.mp4", 4096)
    jobs_module.save_job(tmp_path, job)
    r = client.get(f"/api/jobs/{job_id}/output")
    assert r.status_code == 409


def test_list_jobs(app_client, tmp_path):
    client, runner, _ = app_client
    r = client.get("/api/jobs")
    assert r.status_code == 200
    assert r.json()["jobs"] == []


def test_cleanup_post(app_client, tmp_path):
    client, runner, _ = app_client
    job_id = "123e4567-e89b-12d3-a456-426614174000"
    from crowdveil import jobs as jobs_module

    job = jobs_module.new_job(job_id, "clip.mp4", 4096)
    jobs_module.save_job(tmp_path, job)
    r = client.post(f"/api/jobs/{job_id}/cleanup")
    assert r.status_code == 200
    assert r.json()["removed"] is True


class TestAuth:
    def test_401_without_key_when_required(self, tmp_path):
        cfg = get_config()
        cfg = type(cfg)(**{**cfg.__dict__, "api_key": "s3cr3t"})
        app = create_app(tmp_path, cfg, runner=FakeRunner(), web_static_dir="web")
        client = TestClient(app)
        r = client.get("/api/jobs")
        assert r.status_code == 401

    def test_200_with_correct_key(self, tmp_path):
        cfg = get_config()
        cfg = type(cfg)(**{**cfg.__dict__, "api_key": "s3cr3t"})
        app = create_app(tmp_path, cfg, runner=FakeRunner(), web_static_dir="web")
        client = TestClient(app)
        r = client.get("/api/jobs", headers={"Authorization": "Bearer s3cr3t"})
        assert r.status_code == 200

    def test_401_with_wrong_key(self, tmp_path):
        cfg = get_config()
        cfg = type(cfg)(**{**cfg.__dict__, "api_key": "s3cr3t"})
        app = create_app(tmp_path, cfg, runner=FakeRunner(), web_static_dir="web")
        client = TestClient(app)
        r = client.get("/api/jobs", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401


def test_index_serves_spa(app_client):
    client, runner, _ = app_client
    r = client.get("/")
    assert r.status_code == 200
    assert "crowdveil" in r.text.lower()


def test_static_assets_served(app_client):
    client, runner, _ = app_client
    for asset in ("style.css", "app.js"):
        r = client.get(f"/static/{asset}")
        assert r.status_code == 200
        assert len(r.text) > 0
