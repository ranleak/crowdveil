"""GPU pipeline — Phase 1 (discover) and Phase 2 (blur + encode).

This module is importable on a CPU-only dev box, but the model-heavy parts
(detector, embedder) are created and passed in by the caller (see app.py) so
the file can be unit-tested without GPU hardware.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from collections.abc import Callable
from datetime import UTC
from pathlib import Path
from typing import Any

from .blur import gaussian_kernel, pixelate_cell
from .blur import pad_box as _pad
from .codec import decide_codec
from .media import MediaProbe, normalize_dims, probe_video
from .tracking import box_iou, cluster_tracklets

MASK_FILL_GRAY = 32  # solid mid-gray mask

TRACKS_SCHEMA = "crowdveil.tracks.v1"
progress_cb_type = Callable[[int, str], None]


def _progress(cb: progress_cb_type | None, percent: int, note: str = "") -> None:
    if cb is not None:
        try:
            cb(percent, note)
        except Exception:  # noqa: BLE001 - progress callbacks are never fatal
            pass


def utc_now_iso() -> str:
    from datetime import datetime

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def identity_label(index: int) -> str:
    return f"id_{index:04d}"


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def decode_frames(path: str | Path, rotation_deg: int):
    """Yield rotated RGB frames (numpy arrays) in post-rotation orientation."""
    import av

    container = av.open(str(path))
    try:
        video_stream = None
        for s in container.streams:
            if s.type == "video":
                video_stream = s
                break
        if video_stream is None:
            raise RuntimeError("no video stream found in input")
        for frame in container.decode(video_stream):
            img = frame.to_ndarray(format="rgb24")
            rot = rotation_deg % 360
            if rot in (90, 270, 180):
                import cv2

                if rot == 90:
                    img = cv2.rotate(img, cv2.ROTATE_90_CW)
                elif rot == 270:
                    img = cv2.rotate(img, cv2.ROTATE_90_CCW)
                else:
                    img = cv2.rotate(img, cv2.ROTATE_180)
            yield img
    finally:
        container.close()


# ---------------------------------------------------------------------------
# Reservoir of keyframe crops per tracklet (bounded memory, time-diverse picks)
# ---------------------------------------------------------------------------


class Reservoir:
    def __init__(self, limit: int):
        self.limit = limit
        self.items: list[tuple[float, int, Any]] = []  # (score, frame_idx, crop)

    def add(self, score: float, frame_idx: int, crop) -> None:
        self.items.append((score, frame_idx, crop))
        self.items.sort(key=lambda i: -i[0])
        if len(self.items) > self.limit * 4:
            self.items = self.items[: self.limit * 4]

    def top_diverse(self, k: int) -> list[tuple[float, int, Any]]:
        if not self.items:
            return []
        frames = sorted(i[1] for i in self.items)
        span = max(frames) - min(frames) + 1 if len(frames) > 1 else 1
        bucket_size = max(1, span // max(1, k))
        best: dict[int, tuple[float, int, Any]] = {}
        for item in self.items:
            bucket = (item[1] - frames[0]) // bucket_size
            if bucket not in best or item[0] > best[bucket][0]:
                best[bucket] = item
        chosen = sorted(best.values(), key=lambda i: -i[0])
        return chosen[:k]


# ---------------------------------------------------------------------------
# Scene-cut detection (histogram delta on sampled grayscale)
# ---------------------------------------------------------------------------


def detect_cuts(gray_crops: list[tuple[int, Any]], cut_delta_threshold: float) -> list[int]:
    import cv2
    import numpy as np

    if len(gray_crops) < 2:
        return []
    hists = []
    frame_indices = []
    for frame_idx, g in gray_crops:
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype("uint8")
        h = cv2.calcHist([small], [0], None, [64], [0, 256])
        cv2.normalize(h, h, alpha=0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        hists.append(h.flatten())
        frame_indices.append(frame_idx)
    cuts = []
    for i in range(1, len(hists)):
        delta = max(
            0.5 * float(np.sum(np.abs(hists[i] - hists[i - 1]))),
            float(np.max(np.abs(hists[i] - hists[i - 1]))),
        )
        if delta >= cut_delta_threshold:
            cuts.append(frame_indices[i])
    return cuts


def _shot_index_per_frame(shot_ranges: list[tuple[int, int]], total_frames: int) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for i, (s, e) in enumerate(shot_ranges):
        for f in range(s, min(e, total_frames)):
            mapping[f] = i
    return mapping


# ---------------------------------------------------------------------------
# Phase 1 — discover
# ---------------------------------------------------------------------------


def discover(
    input_path: str | Path,
    data_dir: str | Path,
    cfg,
    job: dict,
    *,
    detector: Any,
    embedder: Any,
    probe: MediaProbe | None = None,
    progress_cb: progress_cb_type | None = None,
) -> dict:
    """Full Phase 1: probe → cut scan → detection+tracking → embeddings → clustering.

    Returns the enriched job dict (with `entities`, `unmatched`, `frame_count`).
    """
    import cv2

    t0 = time.time()
    thumb_root = Path(data_dir) / "thumbs"
    thumb_root.mkdir(parents=True, exist_ok=True)

    if probe is None:
        probe = probe_video(input_path)
    rotation = probe.rotation_deg
    fps = probe.fps if probe.fps and probe.fps > 0 else 30.0

    # ---- pass A: light cut scan (every ~12th sampled frame) ----
    _progress(progress_cb, 5, "scanning scene cuts")
    sampled: list[tuple[int, Any]] = []
    total_frames = 0
    for img in decode_frames(input_path, rotation):
        if total_frames % 12 == 0:
            g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
            sampled.append((total_frames, g))
        total_frames += 1
    cuts = detect_cuts(sampled, cfg.cut_delta_threshold)
    shot_ranges: list[tuple[int, int]] = []
    shot_start = 0
    for cut in cuts:
        if 0 < cut < total_frames and cut > shot_start:
            shot_ranges.append((shot_start, cut))
            shot_start = cut
    shot_ranges.append((shot_start, total_frames))
    shot_by_frame = _shot_index_per_frame(shot_ranges, total_frames)

    _progress(progress_cb, 35, "detecting faces")

    # ---- pass B: face detection + shot-aware tracking ----
    tracklets: list[dict] = []
    current_shot = -1
    frame_idx = 0
    last_progress_at = -150

    for img in decode_frames(input_path, rotation):
        faces = detector.detect(img)
        current_shot = shot_by_frame.get(frame_idx, 0)

        # shot boundary: close any tracklet alive in a DIFFERENT shot.
        # Tracklets are NOT removed from the list — their detections must
        # survive in tracks.json (thumbnails, clusters, Phase 2 blurs).
        for t in tracklets:
            if t["alive"] and t.get("shot_index") != current_shot:
                t["alive"] = False

        used_face_idx: set[int] = set()
        used_tracklet_idx: set[int] = set()

        for ti, t in enumerate(tracklets):
            if not t["alive"]:
                continue
            best = None
            last_box = t["last_box"]
            last_frame = t["last_frame"]
            if frame_idx - last_frame > gap_frames_from_cfg(cfg):
                t["alive"] = False
                continue
            for j, f in enumerate(faces):
                if j in used_face_idx:
                    continue
                box = tuple(int(v) for v in f["box"])
                iou = box_iou(last_box, box)
                if iou < 0.10:
                    continue
                center_dist = math.hypot(
                    (box[0] + box[2] / 2) - (last_box[0] + last_box[2] / 2),
                    (box[1] + box[3] / 2) - (last_box[1] + last_box[3] / 2),
                )
                limit = max(box[2], box[3], last_box[2], last_box[3])
                if center_dist > limit * 1.5:
                    continue
                score = iou - (center_dist / max(box[2], box[3], 1)) / 100.0
                if best is None or score > best[0]:
                    best = (score, j)
            if best is not None:
                _, j = best
                face = faces[j]
                box = tuple(int(v) for v in face["box"])
                conf = float(face["confidence"])
                t["detections"].append([frame_idx, box, conf])
                t["last_box"] = box
                t["last_conf"] = conf
                t["last_frame"] = frame_idx
                used_tracklet_idx.add(ti)
                used_face_idx.add(j)
                # reservoir add (keyframe crop)
                h, w = img.shape[:2]
                x, y, bw, bh = box
                pad_box = _pad(x, y, bw, bh, cfg.face_pad_frac, w, h)
                crop = img[
                    max(0, pad_box.y) : min(h, pad_box.y + pad_box.h), max(0, pad_box.x) : min(w, pad_box.x + pad_box.w)
                ]
                if crop.size > 0:
                    crop_gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if len(crop.shape) == 3 else crop
                    score = (pad_box.w * pad_box.h) * float(cv2.Laplacian(crop_gray, cv2.CV_64F).var())
                    t["reservoir"].add(score, frame_idx, crop)

        # unmatched faces → new tracklets
        for j, f in enumerate(faces):
            if j in used_face_idx:
                continue
            box = tuple(int(v) for v in f["box"])
            conf = float(f["confidence"])
            tracklets.append(
                {
                    "id": f"t{len(tracklets) + 1:05d}",
                    "alive": True,
                    "shot_index": current_shot,
                    "detections": [[frame_idx, box, conf]],
                    "first_frame": frame_idx,
                    "last_frame": frame_idx,
                    "last_box": box,
                    "last_conf": conf,
                    "reservoir": Reservoir(cfg.embed_keyframes or 4),
                }
            )
            used_face_idx.add(j)

        # compact tracklets that died (gap exceeded) — mark and let them be reused next frames
        if frame_idx - last_progress_at >= 150:
            last_progress_at = frame_idx
            pct = int(35 + 42 * (frame_idx / max(1, total_frames)))
            _progress(progress_cb, pct, "detecting faces")
        frame_idx += 1

    # close all tracklets
    for t in tracklets:
        t["alive"] = False

    # drop trivial tracklets
    tracklets = [t for t in tracklets if t["detections"] and len(t["detections"]) >= 2]

    _progress(progress_cb, 82, "embedding keyframes")

    # ---- keyframe selection + thumbnails + embeddings ----
    thumb_records: list[dict] = []  # {tracklet_idx, crop, frame_idx, box, score}
    all_crops: list = []
    key_meta: list[tuple[int, int, tuple, Any, float]] = []
    for ti, t in enumerate(tracklets):
        if not t["reservoir"].items:
            continue
        picks = t["reservoir"].top_diverse(cfg.embed_keyframes or 4)
        for score, frame_idx_of, crop in picks:
            box = None
            for d in t["detections"]:
                if d[0] == frame_idx_of:
                    box = tuple(int(v) for v in d[1])
                    break
            if box is None:
                # fall back to nearest detection
                d = min(t["detections"], key=lambda d: abs(d[0] - frame_idx_of))
                box = tuple(int(v) for v in d[1])
            key_meta.append((ti, frame_idx_of, box, crop, score))
            all_crops.append(crop)
            thumb_records.append(
                {"tracklet_idx": ti, "frame_idx": frame_idx_of, "box": box, "crop": crop, "score": score}
            )

    all_embs: list[list[float]] = []
    if all_crops and embedder is not None:
        try:
            all_embs = embedder.embed(all_crops) or []
        except Exception:  # noqa: BLE001
            all_embs = []

    # per-tracklet average embedding
    avg_by_tracklet: dict[int, list[float]] = {}
    cursor = 0
    tracklet_emb_counts: dict[int, int] = {}
    for ti, _, _, crop, _score in key_meta:
        if cursor >= len(all_embs):
            break
        emb = all_embs[cursor]
        cursor += 1
        if not emb:
            continue
        if ti not in avg_by_tracklet:
            avg_by_tracklet[ti] = [0.0] * len(emb)
            tracklet_emb_counts[ti] = 0
        prev = avg_by_tracklet[ti]
        for i in range(len(prev)):
            prev[i] += emb[i]
        tracklet_emb_counts[ti] = tracklet_emb_counts.get(ti, 0) + 1
    avg_by_tracklet = {ti: [v / max(1, tracklet_emb_counts[ti]) for v in avg_by_tracklet[ti]] for ti in avg_by_tracklet}

    _progress(progress_cb, 92, "clustering identities")

    valid_ids = [ti for ti in avg_by_tracklet]
    valid_embs = [avg_by_tracklet[ti] for ti in valid_ids]
    clusters = cluster_tracklets(valid_embs, cfg.cluster_sim_threshold)

    identity_of: dict[int, str] = {}  # tracklet idx -> identity id
    tracklet_id_to_cluster: dict[int, str] = {}
    for cidx, members in enumerate(clusters):
        identity_id = identity_label(cidx)
        for member in members:
            ti = valid_ids[member]
            identity_of[ti] = identity_id
            tracklet_id_to_cluster[ti] = identity_id

    # entities list
    fps_val = fps
    entities: list[dict] = []
    for cidx, members in enumerate(clusters):
        identity_id = identity_label(cidx)
        ti_list = [valid_ids[m] for m in members]
        dets = [d for ti in ti_list for d in tracklets[ti]["detections"]]
        detection_count = sum(len(tracklets[ti]["detections"]) for ti in ti_list)
        avg_conf = (sum(d[2] for d in dets) / len(dets)) if dets else 0.0
        start_f = min(tracklets[ti]["first_frame"] for ti in ti_list)
        end_f = max(tracklets[ti]["last_frame"] for ti in ti_list)
        total_seconds = (end_f - start_f + 1) / fps_val if end_f >= start_f else 0.0
        timestamps = [[tracklets[ti]["first_frame"] / fps_val, tracklets[ti]["last_frame"] / fps_val] for ti in ti_list]
        # thumbnails: from keyframes belonging to any of these tracklets
        thumb_infos: list[dict] = []
        for rec in thumb_records:
            ti = rec["tracklet_idx"]
            if ti in ti_list:
                thumb_dir = thumb_root / identity_id
                thumb_dir.mkdir(parents=True, exist_ok=True)
                if len(thumb_infos) >= 4:
                    break
                thumb_path = thumb_dir / f"{len(thumb_infos)}.jpg"
                import cv2 as _cv2

                crop_bgr = cv2.cvtColor(rec["crop"], cv2.COLOR_RGB2BGR)
                _cv2.imwrite(str(thumb_path), crop_bgr, [int(_cv2.IMWRITE_JPEG_QUALITY), 85])
                thumb_infos.append(
                    {"path": f"{identity_id}/{thumb_path.name}", "frame": rec["frame_idx"], "score": rec["score"]}
                )
        entities.append(
            {
                "identity_id": identity_id,
                "tracklets": [tracklets[ti]["id"] for ti in ti_list],
                "detection_count": detection_count,
                "avg_confidence": round(avg_conf, 4),
                "total_duration_sec": round(total_seconds, 2),
                "timestamps": timestamps,
                "thumbs": thumb_infos,
                "low_confidence": avg_conf < cfg.low_confidence_threshold,
                "flagged": False,
            }
        )

    # unmatched: tracklets without ANY cluster (no embedding) — tagged for UX
    unmatched: list[dict] = []
    for ti, t in enumerate(tracklets):
        if identity_of.get(ti) is not None:
            continue
        dets = t["detections"]
        avg_conf = sum(d[2] for d in dets) / max(1, len(dets))
        unmatched.append(
            {
                "tracklet_id": t["id"],
                "detection_count": len(dets),
                "avg_confidence": round(avg_conf, 4),
                "first_frame": t["first_frame"],
                "last_frame": t["last_frame"],
                "shot_index": t["shot_index"],
                "unmatched": True,
            }
        )

    # storage tracklets (compact)
    tracks_out = []
    for ti, t in enumerate(tracklets):
        tracks_out.append(
            {
                "id": t["id"],
                "identity_id": identity_of.get(ti),
                "shot_index": t["shot_index"],
                "detections": t["detections"],
                "first_frame": t["first_frame"],
                "last_frame": t["last_frame"],
                "avg_confidence": round(sum(d[2] for d in t["detections"]) / max(1, len(t["detections"])), 4),
            }
        )

    track_path = Path(data_dir) / "tracks.json"
    save_tracks_json(tracks_out, track_path)

    _progress(progress_cb, 100, "phase 1 complete")

    return {
        "status": "discovered",
        "probe": _probe_dict(probe),
        "tracklets": tracks_out,
        "entities": entities,
        "unmatched": unmatched,
        "shots": [(s, e) for s, e in shot_ranges],
        "frame_count": total_frames,
        "elapsed_sec": time.time() - t0,
    }


def _probe_dict(probe: MediaProbe | None) -> dict | None:
    if probe is None:
        return None
    return {
        "width": probe.width,
        "height": probe.height,
        "raw_width": probe.raw_width,
        "raw_height": probe.raw_height,
        "rotation_deg": probe.rotation_deg,
        "fps": probe.fps,
        "max_fps": probe.max_fps,
        "vfr": probe.vfr,
        "duration_sec": probe.duration_sec,
        "pixel_format": probe.pixel_format,
        "codec_name": probe.codec_name,
        "audio_codec": probe.audio_codec,
        "audio_channels": probe.audio_channels,
        "num_frames": probe.num_frames,
        "container_format": probe.container_format,
    }


def save_tracks_json(tracklets: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": TRACKS_SCHEMA, "tracklets": tracklets}, indent=2))


def load_tracks_json(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    if isinstance(data, dict):
        return list(data.get("tracklets") or [])
    return []


def gap_frames_from_cfg(cfg) -> int:
    return int(getattr(cfg, "gap_frames", 6) or 6)  # frames without detection before a tracklet ends


# ---------------------------------------------------------------------------
# Phase 2 — blur + encode
# ---------------------------------------------------------------------------


def apply_blur(img, box, style: str):
    """Blur the given ROI (x,y,w,h) in a copy of `img`."""
    import cv2
    import numpy as np

    h_img, w_img = img.shape[:2]
    x, y, w, h = box
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = min(w, w_img - x)
    h = min(h, h_img - y)
    if w <= 0 or h <= 0:
        return img
    roi = img[y : y + h, x : x + w]
    style = (style or "gaussian").lower()
    face_w = max(w, h)
    if style == "pixelate":
        cell = pixelate_cell(face_w)
        small_w = max(1, int(w / cell))
        small_h = max(1, int(h / cell))
        small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        roi = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    elif style == "mask":
        roi = np.full_like(roi, MASK_FILL_GRAY)
    else:
        kernel = gaussian_kernel(face_w)
        sigma = (kernel - 1) / 6.0 + 0.5
        roi = cv2.GaussianBlur(roi, (kernel, kernel), sigma)
    out = img.copy()
    out[y : y + h, x : x + w] = roi
    return out


def blur_tracklet_box(img, box, blur_style: str, cfg):
    frame_h, frame_w = img.shape[:2]
    x, y, w, h = box
    pad = _pad(x, y, w, h, cfg.face_pad_frac, frame_w, frame_h)
    return apply_blur(img, (pad.x, pad.y, pad.w, pad.h), blur_style)


def _interpolated_box(tracklet: dict, frame_idx: int) -> tuple[int, int, int, int] | None:
    dets = tracklet.get("detections") or []
    if not dets:
        return None
    frames = [d[0] for d in dets]
    if frame_idx < min(frames) - 6 or frame_idx > max(frames) + 6:
        return None
    for i in range(len(dets) - 1):
        if dets[i][0] <= frame_idx <= dets[i + 1][0]:
            f0, f1 = dets[i][0], dets[i + 1][0]
            if f1 == f0:
                return tuple(dets[i][1])
            t = (frame_idx - f0) / float(f1 - f0)
            b0 = dets[i][1]
            b1 = dets[i + 1][1]
            x = b0[0] + (b1[0] - b0[0]) * t
            y = b0[1] + (b1[1] - b0[1]) * t
            w = b0[2] + (b1[2] - b0[2]) * t
            h = b0[3] + (b1[3] - b0[3]) * t
            return (int(round(x)), int(round(y)), int(round(w)), int(round(h)))
    return tuple(dets[0][1]) if frame_idx <= dets[0][0] else tuple(dets[-1][1])


def _encode_cmd(input_path, output_path, probe, decision, audio_mode, out_w, out_h) -> list[str]:
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        f"{(probe.fps or 30.0):.6f}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-i",
        "-",
    ]
    if audio_mode != "none":
        cmd += ["-i", str(input_path)]
    cmd += ["-map", "0:v"]
    if audio_mode != "none":
        cmd += ["-map", "1:a:0"]
    video_enc = decision.hw_encoder
    cmd += ["-c:v", video_enc]
    cmd += _encoder_args(video_enc)
    cmd += ["-pix_fmt", "yuv420p"]
    if audio_mode == "copy":
        cmd += ["-c:a", "copy"]
    elif audio_mode == "transcode":
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    cmd += ["-movflags", "+faststart"]
    cmd += [str(output_path)]
    return cmd


def _encoder_args(encoder: str) -> list[str]:
    if encoder.endswith("_nvenc"):
        return ["-preset", "slow", "-cq", "23"]
    if encoder == "libx264":
        return ["-preset", "medium", "-crf", "23"]
    if encoder == "libsvtav1":
        return ["-preset", "7", "-crf", "34"]
    return ["-preset", "medium", "-crf", "23"]


class EncodingError(RuntimeError):
    pass


def blur_and_encode(
    input_path: str | Path,
    output_path: str | Path,
    tracks: list[dict],
    selection_blur_tracklet_ids: list[str] | None = None,
    *,
    probe: MediaProbe,
    cfg,
    blur_style: str = "gaussian",
    progress_cb: progress_cb_type | None = None,
) -> dict:
    """Apply blurs + encode the output MP4. Returns summary dict."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    width, height = normalize_dims(probe)

    video_decision = decide_codec(width, height, probe.fps or 30.0)
    video_enc = video_decision.hw_encoder
    audio_mode = "none"
    if probe.audio_codec:
        audio_mode = "copy" if probe.audio_codec in ("aac", "mp3") else "transcode"

    blur_set = set(selection_blur_tracklet_ids or [])
    tracklets_to_blur = [t for t in tracks if t.get("id") in blur_set]

    t0 = time.time()
    frames_written = 0

    cmd = _encode_cmd(input_path, output_path, probe, video_decision, audio_mode, width, height)

    tmp_output_dir = output_path.parent
    tmp_output = tmp_output_dir / (output_path.stem + ".tmp.mp4")
    if tmp_output.exists():
        tmp_output.unlink()

    cmd = cmd[:-1] + [str(tmp_output)]  # replace final dst with temp, rename at end

    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=os.environ.copy(),
    ) as proc:
        for frame_idx, img in enumerate(decode_frames(input_path, probe.rotation_deg)):
            # blur all active tracklets in the blur set
            for t in tracklets_to_blur:
                box = _interpolated_box(t, frame_idx)
                if box is not None:
                    img = blur_tracklet_box(img, box, blur_style, cfg)
            try:
                proc.stdin.write(img.tobytes())
            except BrokenPipeError:
                break
            frames_written += 1
            if frames_written % 60 == 0:
                _progress(progress_cb, min(99, int(99 * frames_written / max(1, probe.num_frames or 60))), "encoding")
        try:
            proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        stdout, stderr = proc.communicate()
        if proc.returncode != 0:
            detail = stderr.decode(errors="replace")[:800] if stderr else ""
            raise EncodingError(f"ffmpeg encoding failed (rc={proc.returncode}): {detail}")

    tmp_output.replace(output_path)

    _progress(progress_cb, 100, "encoding complete")

    return {
        "status": "completed",
        "encoder": video_enc,
        "video_codec": video_decision.video_codec,
        "container": "mp4",
        "audio_mode": audio_mode,
        "width": width,
        "height": height,
        "fps": probe.fps,
        "frames_written": frames_written,
        "elapsed_sec": time.time() - t0,
        "output_path": str(output_path),
    }
