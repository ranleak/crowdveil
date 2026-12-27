"""FastAPI web app — orchestration layer for crowdveil.

Responsibilities of the CPU web app:
- accept video uploads, validate them, persist the input to the Modal Volume
- spawn GPU Phase 1 (discover) and Phase 2 (blur + encode) via `runner`
- serve progress, thumbnails, identity metadata, selection submission,
  final output streaming, cleanup, and static SPA assets
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from . import jobs
from .logging_utils import error, info
from .pipeline import load_tracks_json, save_tracks_json
from .select import Entity, SelectionError, Tracklet, resolve_selection
from .validation import check_extension, validate_upload_bytes


class RunnerProtocol:
    def phase1_spawn(self, job_id: str) -> None:
        raise NotImplementedError

    def phase2_spawn(self, job_id: str, selection: dict) -> None:
        raise NotImplementedError


def _entity_from_dict(d: dict) -> Entity:
    return Entity(
        identity_id=d.get("identity_id", ""),
        tracklets=list(d.get("tracklets") or []),
        detection_count=d.get("detection_count", 0),
        avg_confidence=d.get("avg_confidence", 0.0),
        total_duration_sec=d.get("total_duration_sec", 0.0),
        timestamps=[tuple(t) for t in (d.get("timestamps") or [])],
        thumbs=list(d.get("thumbs") or []),
        low_confidence=bool(d.get("low_confidence", False)),
        flagged=bool(d.get("flagged", False)),
    )


def _tracklet_from_dict(t: dict) -> Tracklet:
    dets = t.get("detections") or []
    first = t.get("first_frame") or (dets[0][0] if dets else 0)
    last = t.get("last_frame") or (dets[-1][0] if dets else 0)
    return Tracklet(
        tracklet_id=t.get("id") or t.get("tracklet_id") or "",
        identity_id=t.get("identity_id"),
        detection_count=t.get("detection_count") or len(dets),
        avg_confidence=t.get("avg_confidence") or 0.0,
        frame_range=(first, last),
        bbox=tuple(t.get("avg_box") or (0, 0, 0, 0)),
    )


def _public_job_payload(job: dict, data_dir: Path, progress: dict | None) -> dict:
    probe = job.get("probe") or {}
    output = job.get("output") or {}
    entities_out = []
    for e in job.get("entities") or []:
        ent = dict(e)
        thumb_urls = []
        for t in e.get("thumbs") or []:
            name = Path(t.get("path") or t.get("name") or "thumb.jpg").name
            thumb_urls.append(
                {
                    "url": f"/api/jobs/{job['job_id']}/thumbs/{e.get('identity_id')}/{name}",
                    "frame": t.get("frame"),
                    "score": t.get("score"),
                }
            )
        ent["thumb_urls"] = thumb_urls
        entities_out.append(ent)
    return {
        "schema": job.get("schema"),
        "job_id": job.get("job_id"),
        "status": job.get("status"),
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
        "failure_reason": job.get("failure_reason"),
        "input": job.get("input") or {},
        "probe": probe,
        "entities": entities_out,
        "unmatched": job.get("unmatched") or [],
        "unmatched_count": len(job.get("unmatched") or []),
        "output": {
            "available": bool(output.get("output_path")),
            **{k: v for k, v in output.items() if k != "output_path"},
        },
        "selection": job.get("selection"),
        "progress": progress,
        "upload_filename": (job.get("input") or {}).get("filename"),
    }


def create_app(
    data_dir: str | Path,
    cfg,
    runner: RunnerProtocol | None = None,
    web_static_dir: str | Path = "web",
) -> FastAPI:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="crowdveil", version="0.1.0", docs_url=None, redoc_url=None, openapi_url=None)

    # --- auth ---

    async def check_auth(request: Request):
        if not cfg.api_key:
            return
        auth = request.headers.get("authorization", "")
        token = auth.removeprefix("Bearer ").strip()
        if token != cfg.api_key:
            raise HTTPException(status_code=401, detail="unauthorized")

    # --- static SPA ---
    web_static_dir = Path(web_static_dir)
    has_static = web_static_dir.is_dir() and (web_static_dir / "index.html").exists()

    @app.get("/")
    async def index():
        if has_static:
            return FileResponse(web_static_dir / "index.html")
        return JSONResponse({"service": "crowdveil", "status": "up"})

    if has_static:
        app.mount("/static", StaticFiles(directory=str(web_static_dir), html=True), name="static")

    def _check_job_or_404(job_id: str) -> dict:
        try:
            jobs.assert_safe_job_id(job_id)
        except Exception:
            raise HTTPException(status_code=404, detail="not found")
        job = jobs.load_job(data_dir, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    # --- routes ---

    @app.get("/api/health")
    async def health():
        return {"ok": True, "service": "crowdveil"}

    @app.get("/api/jobs")
    async def list_jobs(_auth: None = Depends(check_auth)):
        items = []
        if data_dir.exists():
            for d in sorted(data_dir.iterdir()):
                if not d.is_dir():
                    continue
                try:
                    jobs.assert_safe_job_id(d.name)
                except Exception:
                    continue
                job = jobs.load_job(data_dir, d.name)
                if not job:
                    continue
                items.append(
                    {
                        "job_id": job.get("job_id"),
                        "status": job.get("status"),
                        "created_at": job.get("created_at"),
                        "filename": (job.get("input") or {}).get("filename"),
                        "faces": len(job.get("entities") or []),
                    }
                )
        return {"jobs": items[:50]}

    @app.post("/api/jobs", status_code=202)
    async def create_job(request: Request, file: UploadFile = File(...), _auth: None = Depends(check_auth)):
        filename = file.filename or "upload"
        ext = check_extension(filename)
        head = await file.read(4096)
        await file.seek(0)
        verdict = validate_upload_bytes(head, filename)
        if not verdict.ok:
            raise HTTPException(status_code=400, detail=verdict.reason)

        max_bytes = cfg.max_upload_mb * 1024 * 1024
        job_id = str(uuid.uuid4())
        job_dir = jobs.job_dir(data_dir, job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        safe_suffix = ext or ".bin"
        dest = job_dir / f"input{safe_suffix}"
        written = 0
        try:
            with open(dest, "wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise _PayloadTooLarge()
                    out.write(chunk)
        except _PayloadTooLarge:
            import shutil

            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=413, detail=f"upload exceeds {cfg.max_upload_mb} MB limit")

        if written == 0:
            import shutil

            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail="empty upload")

        job = jobs.new_job(job_id, filename, written)
        job["input"]["path"] = str(dest.relative_to(data_dir))
        jobs.save_job(data_dir, job)

        if runner is None:
            import shutil

            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=503, detail="GPU runner not configured — local dev mode")
        try:
            runner.phase1_spawn(job_id)
        except Exception as exc:  # noqa: BLE001
            error("phase1 spawn failed", job_id=job_id, detail=str(exc))
            import shutil

            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=502, detail="failed to start Phase 1 worker")

        job["status"] = "discovering"
        jobs.save_job(data_dir, job)
        info("job created", job_id=job_id, filename=filename, bytes=written)
        return {
            "job_id": job_id,
            "status": "discovering",
            "message": "Phase 1 (face discovery) started",
        }

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, _auth: None = Depends(check_auth)):
        job = _check_job_or_404(job_id)
        return _public_job_payload(job, data_dir, jobs.load_progress(data_dir, job_id))

    @app.get("/api/jobs/{job_id}/status")
    async def get_status(job_id: str, _auth: None = Depends(check_auth)):
        job = _check_job_or_404(job_id)
        return {
            "job_id": job_id,
            "status": job.get("status"),
            "progress": jobs.load_progress(data_dir, job_id),
            "failure_reason": job.get("failure_reason"),
        }

    @app.get("/api/jobs/{job_id}/events")
    async def get_events(job_id: str, _auth: None = Depends(check_auth)):
        try:
            jobs.assert_safe_job_id(job_id)
        except Exception:
            raise HTTPException(status_code=404, detail="not found")

        async def gen():
            last_status = None
            for _ in range(180):
                try:
                    job = jobs.load_job(data_dir, job_id)
                    if job is None:
                        yield 'data: {"error":"not_found"}\n\n'
                        return
                    status = job.get("status")
                    if status != last_status:
                        last_status = status
                        progress = jobs.load_progress(data_dir, job_id)
                        yield f"data: {json.dumps({'status': status, 'progress': progress})}\n\n"
                    if status in jobs.TERMINAL_STATUSES:
                        return
                except Exception as exc:  # noqa: BLE001
                    yield f'data: {{"error":"{exc}"}}\n\n'
                    return
                await asyncio.sleep(2)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/api/jobs/{job_id}/thumbs/{identity}/{filename}")
    async def get_thumb(job_id: str, identity: str, filename: str, _auth: None = Depends(check_auth)):
        try:
            jobs.assert_safe_job_id(job_id)
        except Exception:
            raise HTTPException(status_code=404, detail="not found")
        # path traversal rejection
        if (
            "/" in identity
            or "\\" in identity
            or ".." in identity
            or "/" in filename
            or "\\" in filename
            or ".." in filename
        ):
            raise HTTPException(status_code=404, detail="not found")
        thumbs = jobs.thumbs_dir(data_dir, job_id)
        candidate = thumbs / identity / filename
        # belt-and-braces: resolved path must stay inside thumbs
        try:
            candidate.resolve().relative_to(thumbs.resolve())
        except Exception:
            raise HTTPException(status_code=404, detail="not found")
        if candidate.is_file():
            return FileResponse(candidate, media_type="image/jpeg")
        raise HTTPException(status_code=404, detail="thumbnail not found")

    @app.post("/api/jobs/{job_id}/merge")
    async def merge_clusters(job_id: str, request: Request, _auth: None = Depends(check_auth)):
        job = _check_job_or_404(job_id)
        if job.get("status") not in ("discovered",):
            raise HTTPException(status_code=409, detail="job must be in discovered state to merge clusters")
        body = await request.json()
        ids = body.get("ids") or []
        if not isinstance(ids, list) or len(ids) != 2:
            raise HTTPException(status_code=400, detail="expected ids: [a, b]")
        a_id, b_id = ids
        if a_id == b_id:
            raise HTTPException(status_code=400, detail="merge requires different clusters")
        entities = job.get("entities") or []
        a = next((e for e in entities if e.get("identity_id") == a_id), None)
        b = next((e for e in entities if e.get("identity_id") == b_id), None)
        if a is None or b is None:
            raise HTTPException(status_code=404, detail="one or both clusters not found")

        # b merges INTO a — a is the canonical id
        merged_tracklets = sorted(set(a.get("tracklets") or []) | set(b.get("tracklets") or []))
        merged_timestamps = list(a.get("timestamps") or [])
        for ts in b.get("timestamps") or []:
            if ts not in merged_timestamps:
                merged_timestamps.append(ts)
        merged_timestamps.sort(key=lambda t: t[0])
        merged_detection_count = int(a.get("detection_count") or 0) + int(b.get("detection_count") or 0)
        # clean weighted average confidence
        total_dets = max(1, int(a.get("detection_count") or 0) + int(b.get("detection_count") or 0))
        merged_conf = round(
            (
                float(a.get("avg_confidence") or 0.0) * int(a.get("detection_count") or 0)
                + float(b.get("avg_confidence") or 0.0) * int(b.get("detection_count") or 0)
            )
            / total_dets,
            4,
        )
        merged = {
            "identity_id": a_id,
            "tracklets": merged_tracklets,
            "detection_count": merged_detection_count,
            "avg_confidence": merged_conf,
            "total_duration_sec": round(
                float(a.get("total_duration_sec") or 0.0) + float(b.get("total_duration_sec") or 0.0), 2
            ),
            "timestamps": merged_timestamps,
            "thumbs": a.get("thumbs") or [],
            "low_confidence": bool(a.get("low_confidence") or b.get("low_confidence")),
            "flagged": bool(a.get("flagged") or b.get("flagged")),
        }

        new_entities = [merged if e.get("identity_id") == a_id else e for e in entities]
        new_entities = [e for e in new_entities if e.get("identity_id") != b_id]

        # rewrite tracks.json identity mapping
        tracks_path = jobs.tracks_file(data_dir, job_id)
        if tracks_path.exists():
            tracks = load_tracks_json(tracks_path)
            for t in tracks:
                if t.get("identity_id") == b_id:
                    t["identity_id"] = a_id
            save_tracks_json(tracks, tracks_path)

        # copy b's thumb files into a's dir (namespaced on collision)
        thumbs_dir = jobs.thumbs_dir(data_dir, job_id)
        b_dir = thumbs_dir / b_id
        a_dir = thumbs_dir / a_id
        added_thumbs = []
        if b_dir.is_dir():
            a_dir.mkdir(parents=True, exist_ok=True)
            from shutil import copy2

            for tf in sorted(b_dir.glob("*.jpg")):
                target = a_dir / tf.name
                if target.exists():
                    target = a_dir / f"b_{tf.name}"
                try:
                    copy2(tf, target)
                    added_thumbs.append({"path": f"{a_id}/{target.name}", "frame": None, "score": None})
                except Exception:  # noqa: BLE001
                    pass
        merged["thumbs"] = list(merged.get("thumbs") or []) + added_thumbs
        new_entities = [merged if e.get("identity_id") == a_id else e for e in new_entities]
        job["entities"] = new_entities
        jobs.save_job(data_dir, job)

        info("clusters merged", job_id=job_id, a_id=a_id, b_id=b_id)
        return {"status": "ok", "entities": new_entities}

    @app.post("/api/jobs/{job_id}/flag")
    async def flag_entity(job_id: str, request: Request, _auth: None = Depends(check_auth)):
        job = _check_job_or_404(job_id)
        body = await request.json()
        identity_id = body.get("identity_id")
        flag = bool(body.get("flag", True))
        entities = job.get("entities") or []
        for e in entities:
            if e.get("identity_id") == identity_id:
                e["flagged"] = flag
                job["entities"] = entities
                jobs.save_job(data_dir, job)
                return {"status": "ok", "identity_id": identity_id, "flagged": flag}
        raise HTTPException(status_code=404, detail="entity not found")

    @app.post("/api/jobs/{job_id}/select")
    async def select_faces(job_id: str, request: Request, _auth: None = Depends(check_auth)):
        job = _check_job_or_404(job_id)
        if job.get("status") != "discovered":
            raise HTTPException(
                status_code=409, detail=f"job must be discovered before selecting faces (status={job.get('status')})"
            )
        body = await request.json()
        mode = body.get("mode") or "selected"
        keep_one_id = body.get("keep_one_id")
        blur_ids = body.get("blur_ids") or []
        strict = bool(body.get("strict", False))
        blur_style = body.get("blur_style") or cfg.blur_style_default
        if blur_style not in ("gaussian", "pixelate", "mask"):
            raise HTTPException(status_code=400, detail="unknown blur_style")

        entities = [_entity_from_dict(e) for e in (job.get("entities") or [])]
        tracks_path = jobs.tracks_file(data_dir, job_id)
        tracklets_raw = load_tracks_json(tracks_path) if tracks_path.exists() else []
        unmatched_raw = job.get("unmatched") or []
        all_tracklets = [_tracklet_from_dict(t) for t in tracklets_raw]
        for u in unmatched_raw:
            all_tracklets.append(_tracklet_from_dict(u))

        try:
            selection = resolve_selection(
                entities,
                all_tracklets,
                mode=mode,
                blur_ids=blur_ids,
                keep_one_id=keep_one_id,
                strict=strict,
                low_confidence_threshold=cfg.low_confidence_threshold,
            )
        except SelectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        sel_dict = {
            "mode": mode,
            "blur_ids": list(blur_ids) if mode == "selected" else None,
            "keep_one_id": keep_one_id if mode == "keep_one" else None,
            "blur_style": blur_style,
            "strict": strict,
            "faces_blurred": selection.faces_blurred,
            "blur_identity_count": selection.blur_identity_count,
            "kept_identity_id": selection.kept_identity_id,
            "blur_tracklet_ids": sorted(selection.blur_tracklet_ids),
        }
        job["selection"] = sel_dict
        jobs.save_job(data_dir, job)

        if runner is None:
            return {"status": "error", "detail": "GPU runner not configured (local dev mode)"}
        try:
            runner.phase2_spawn(job_id, sel_dict)
        except Exception as exc:  # noqa: BLE001
            error("phase2 spawn failed", job_id=job_id, detail=str(exc))
            raise HTTPException(status_code=502, detail="failed to start Phase 2 worker")

        job["status"] = "encoding"
        jobs.save_job(data_dir, job)
        info("selection recorded", job_id=job_id, mode=mode, keep_one_id=keep_one_id, strict=strict)
        return {"status": "encoding", "selection": sel_dict}

    @app.get("/api/jobs/{job_id}/output")
    async def get_output(job_id: str, request: Request, _auth: None = Depends(check_auth)):
        job = _check_job_or_404(job_id)
        if job.get("status") != "completed":
            raise HTTPException(status_code=409, detail="output not ready")
        output_path = jobs.output_file(data_dir, job_id)
        if not output_path.exists():
            raise HTTPException(status_code=404, detail="output file missing")
        size = output_path.stat().st_size
        inline_mode = request.query_params.get("preview") == "1"
        disposition = "inline" if inline_mode else "attachment"
        range_header = request.headers.get("range", "").strip()
        if range_header.startswith("bytes="):
            try:
                spec = range_header[len("bytes=") :].split(",")[0].strip()
                if "-" in spec:
                    a, b = spec.split("-", 1)
                    start = int(a) if a else 0
                    end = int(b) if b else size - 1
                    if start >= size or start > end:
                        raise ValueError("bad range")
                    end = min(end, size - 1)
                    length = end - start + 1
                else:
                    raise ValueError("bad range")
            except ValueError:
                return JSONResponse({"detail": "invalid range"}, status_code=416)

            def gen():
                with open(output_path, "rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        yield chunk

            return StreamingResponse(
                gen(),
                status_code=206,
                media_type="video/mp4",
                headers={
                    "Content-Range": f"bytes {start}-{end}/{size}",
                    "Content-Length": str(length),
                    "Accept-Ranges": "bytes",
                    "Content-Disposition": f'{disposition}; filename="crowdveil-{job_id[:8]}.mp4"',
                    "Cache-Control": "no-store",
                },
            )

        def full_gen():
            with open(output_path, "rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    yield chunk

        return StreamingResponse(
            full_gen(),
            media_type="video/mp4",
            headers={
                "Content-Type": "video/mp4",
                "Content-Disposition": f'{disposition}; filename="crowdveil-{job_id[:8]}.mp4"',
                "Accept-Ranges": "bytes",
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/jobs/{job_id}/cleanup")
    async def cleanup_job(job_id: str, _auth: None = Depends(check_auth)):
        try:
            jobs.assert_safe_job_id(job_id)
        except Exception:
            raise HTTPException(status_code=404, detail="not found")
        try:
            removed = jobs.cleanup_job(data_dir, job_id)
        except Exception as exc:  # noqa: BLE001
            error("cleanup failed", job_id=job_id, detail=str(exc))
            raise HTTPException(status_code=500, detail="cleanup failed")
        return {"status": "ok" if removed else "not_found", "removed": removed}

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        # Sanitize error responses; never leak internals
        error("unhandled error", path=request.url.path, detail=str(exc))
        return JSONResponse({"detail": "internal error"}, status_code=500)

    return app


class _PayloadTooLarge(Exception):
    pass


def create_local_app(
    data_dir: str | Path = "data",
    cfg=None,
    static_dir: str | Path = "web",
) -> FastAPI:
    from .config import get_config

    cfg = cfg or get_config()
    return create_app(data_dir, cfg, runner=None, web_static_dir=static_dir)
