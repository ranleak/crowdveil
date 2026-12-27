# crowdveil

> **Selective face privacy for multi-shot video.**
> GPU-accelerated video face anonymizer on Modal. Track identities across cuts, blur selected faces or keep just one, and export H.264/AV1 MP4s.

`crowdveil` is a two-phase asynchronous face-privacy pipeline:

- **Phase 1 · Discover (GPU)** — upload a video, detect faces, track them across shots (respecting scene cuts), embed keyframes per tracklet and cluster them into **identities** (one identity = one person across cuts), then hand the result to the web UI.
- **Phase 2 · Blur + Encode (GPU)** — given the user's selection, blur just the tracked faces (with strict/unmatched handling), encode the output MP4 with hardware acceleration, and hand the file back to the user.

The web UI (served by the same FastAPI app) lets you upload a video, review discovered identities with thumbnails + confidence + timestamp ranges, merge/flag clusters, pick a keep-one/blur-selected mode with a blur style and a strict toggle, then download (and preview) the blurred MP4.

---

## Architecture

```
┌────────────────────────────── web browser ─────────────────────────────┐
│  SPA (index.html + app.js) — uploads, identity grid, selection,        │
│  preview & download, deletion                                          │
└──────────────┬──────────────────────────────────────────────────────────┘
               │ HTTP (multipart upload / JSON / SSE)
               ▼
┌────────────────────────────── Modal app ──────────────────────────────┐
│  CPU web function (FastAPI)                                           │
│  · validates + streams upload to Modal Volume                          │
│  · spawns GPU sub-functions (fire & forget)                            │
│  · serves status/thumbnails/selection/output                           │
│  · TTL cleanup + post-download delete endpoint                         │
│                                                                    │
│  GPU sub-functions (L4, shared image)                                   │
│  · Phase 1: decode → scene-cut scan → YuNet detection → shot-aware    │
│    tracking → embedding keyframes → ArcFace-class clusters → tracks  │
│  · Phase 2: cached tracks → ROI blur → NVENC encode → output.mp4      │
│                                                                    │
│  Modal Volume (crowdveil-data)                                         │
│  /data/{job_id}/input.*        original upload                        │
│  /data/{job_id}/tracks.json     per-tracklet boxes + identity ids     │
│  /data/{job_id}/thumbs/{id}/…  representative thumbnails              │
│  /data/{job_id}/progress.json   live progress snapshot                 │
│  /data/{job_id}/job.json        metadata + entities + status           │
│  /data/{job_id}/output.mp4      final encoded output                   │
│  periodic Volume.reload()/commit() between containers                  │
└──────────────────────────────────────────────────────────────────────┬─┘
```

**Why `cls` vs functions?** Phase 1 and Phase 2 are separate Modal **functions** (not one cls) so that:
1. The deployment shape matches the two-phase async workflow (spawn → poll → select → spawn → poll → stream) — the main CPU web function fires a *separate* GPU sub-function for Phase 2 as specified.
2. Each phase can expire/scale independently. We do **not** share unbounded container state across phases — a small cold-start cost is preferable to oversized long-lived containers that hold models between invocations.

Both phases share the same GPU image (baked weights), so whichever function runs first pre-warms the Modal image cache for the other. If you need warm model reuse across phases, convert both functions into a single `@app.cls` worker (`@modal.enter()` loads YuNet + embedding models once per container) — the architecture above makes that a one-line change.

**Zero duplicate AI work:** Phase 2 reads per-frame tracking/identity data from `tracks.json` and never re-runs detection or embeddings.

---

## GPU selection — why L4

The dedicated GPU sub-function runs on **L4** (Ada Lovelace, 24 GB, Modal `gpu="L4"`).

| GPU (Modal) | VRAM | $/s | AV1 encode (NVENC) | Notes |
|---|---|---|---|---|
| T4 | 16 GB | $0.000150 | ❌ (no AV1 NVENC) | Cheapest; forces CPU AV1 encode for >1080p/>30FPS outputs |
| **L4** | **24 GB** | **$0.000206** | ✅ 2× NVENC | **Chosen** — Ada Lovelace + NVDEC decode |
| A10 | 24 GB | $0.000275 | ❌ | Ampere — no AV1 |
| L40S | 48 GB | $0.000553 | ✅ 3× | 2.7× the price; oversized VRAM for this workload |
| A100-40GB | 40 GB | $0.000608 | ❌ (datacenter: no NVENC) | Overkill |
| H100 | 80 GB | $0.001192 | ❌ | 5.8× L4 price |

**Rationale**

1. **Per-second billing vs throughput.** Face detection (YuNet) + embedding extraction + NVENC encode is a memory-bandwidth and codec-pipeline job, not a FLOP-intensive one. An L4 runs the full pipeline in well under the time a T4 would (same NVENC-lite class), while costing $0.74/hr vs $0.54/hr — i.e. ~25% more for materially better AV1 encoding. A useful escape hatch: if strict H.264-only deployments are wanted, T4 is cheaper — documented in `.env.example`.
2. **VRAM headroom (no paying for excess).** Typical job memory use: ~250 MB model weights + ~2 GB working space (1080p batches, ROI blurs). L4's 24 GB is ample; paying for 40-80 GB buys nothing.
3. **Hardware NVENC codec support.** L4 is Ada Lovelace and ships 2× NVENC with **AV1 encode + AV1 decode** (it's also the only datacenter-ish card on the table that supports AV1 hardware encode). T4/A10/A100/H100 are datacenter parts that omit NVENC entirely; we'd fall back to slow CPU AV1 (`libsvtav1`) or — for H.264 — `libx264`, 3–5× slower encode. Since Phase 2 falls back to `libsvtav1`/`libx264` automatically, this is a quality win, not a correctness win — but it is a big quality/speed win on long videos.
4. **Modal per-second billing** (`$0.000206/s`, re-priced 2026-12-07; CPU ≈ $0.0000131/core/s + $0.00000222/GiB/s) means the web CPU function stays tiny (1 CPU @ 2 GB) and cheap, while only the GPU phases and encoding pay for the GPU time.

**Phase 1 on GPU vs CPU:** Phase 1 (detection + embedding) is GPU-bound, so it runs on the L4 worker at the same time as Phase 2 (they share the GPU image and are independent functions). The keyframe embedding step is batched (torch, fp16) and runs over the entire video continuously; the face-detection path is strided so it doesn't bottleneck on every frame. We intentionally do **not** downgrade Phase 1 to CPU even though inference (YuNet + FaceNet) is light — running it on the L4 worker amortizes the cold-start and the shared image with Phase 2 (only ~25–30 s on a cold container).

---

## Model choices & licenses

| Component | Model | Weights | Code | License notes |
|---|---|---|---|---|
| Face detection | YuNet (`cv2.FaceDetectorYN`) | `face_detection_yunet_2023mar.onnx` (~233 KB, OpenCV Zoo) | OpenCV | **MIT License** — permissive for commercial and non-commercial use |
| Face embedding | FaceNet (InceptionResnetV1, 512-D) | `20180402-114759-vggface2.pt` (facenet-pytorch) | facenet-pytorch | **MIT License** for code; VGGFace2-trained weights — per the FaceNet paper and upstream repos, VGGFace2 is a research dataset. Note: VGGFace2 data rights and the exact pretrained-weight grant are separate from the code license; verify commercial use against the upstream sources before shipping publicly |
| Scene-cut detection | Histogram-delta (OpenCV, no model) | — | BSD | — |
| H.264 / H.265 | ffmpeg | | GPL / (libx264) GPL | use `h264_nvenc` (NVENC) for hardware, `libx264` fallback (CPU) |
| AV1 | ffmpeg | | GPL / (libsvtav1) ISC | `av1_nvenc` (hardware) preferred, `libsvtav1` fallback (CPU) |

If you want fully permissive weights for commercial redistribution, **drop FaceNet and use SCRFD + ArcFace with the InsightFace ONNX weights** (Code: MIT; weights: non-commercial research-only) and document the restriction in your deployment — OR drop FaceNet and keep scRFD-only with a different permissive embedding model — see the README's "Production-grade alternatives" note. The default pipeline is honest about what is and isn't commercially licensed.

**Known limitations of the chosen models**

- YuNet targets faces in the ~10×10 to ~300×300 px range; tiny faces (video-scale videos with distant people) need crop-quality tuning.
- FaceNet itself is a generic face recognizer; cross-shot Re-ID quality depends on keyframe selection (sharp / largest crops) — see `CROWDVEIL_EMBED_KEYFRAMES`.

---

## `uv` setup (single source of truth)

This project uses **`uv` exclusively** — no `pip` / `pip-tools` / `poetry` / `venv` commands anywhere.

```bash
# install uv (if you don't have it): see https://docs.astral.sh/uv/getting-started/

# create environment and install the base+dev dependencies
uv sync                 # installs base (FastAPI) + dev (pytest, ruff, httpx) groups

# add / upgrade packages — always via `uv add`
uv add httpx            # base dep
uv add --group ml numpy # ml dependency group
uv add --dev pytest     # dev dependency group

# run the tests
uv run pytest

# run everything inside uv
uv run modal serve app.py     # local dev (ephemeral Modal app, live reload)
uv run modal deploy app.py    # standard deploy (INFO logs)
VERBOSE_LOGGING=1 uv run modal deploy app.py      # verbose deploy
uv run ./deploy.sh --verbose  # same, via the wrapper
```

**Dependency separation**

| Group | Installed in | Contents |
|---|---|---|
| base `[project].dependencies` | web AND gpu images | fastapi, python-multipart, pydantic, uvicorn, modal |
| `[dependency-groups].ml` | GPU Modal image only (Modal `uv_sync(groups=["ml"])`) | torch 2.2.2, torchvision 0.17.2, facenet-pytorch, numpy<2, opencv 4.10, av, onnxruntime |
| `[dependency-groups].dev` | local only (`uv sync`) | pytest, ruff, httpx |

**Modal image integration** (`uv_sync` in `app.py`): the images build with `uv sync --frozen --group ml --no-install-workspace --no-dev --compile-bytecode` — the lockfile is used, dev tools are excluded, and the project itself is not installed (app code is layered with `add_local_python_source("crowdveil")` after the sync so code edits don't invalidate the dependency layer cache). Model weights are baked at build time (`run_commands` after deps install) so **no cold start downloads weights**.

---

## Security configuration

- **API key**: set `CROWDVEIL_API_KEY` in your deploy environment; the deploy script bakes it into the `crowdveil-auth` Modal secret and the web container mounts it. Requests must then send `Authorization: Bearer <key>` or get 401. When the secret is absent, the API is **open** (documented local-testing mode — a public deploy should never run without a key).
- **Upload validation**: extension allowlist, magic-byte sniffing, ffprobe container validity check, size cap (`CROWDVEIL_MAX_UPLOAD_MB`, default 512 MB), resolution/duration limits (`CROWDVEIL_MAX_WIDTH/HEIGHT`, `CROWDVEIL_MAX_DURATION_SEC`).
- **Path safety**: job ids are strict UUIDs; `/{job_id}/...` paths are resolved inside the Volume and never derived from user input.
- **Cleanup**: an hourly Modal scheduled function purges any job directory older than `CROWDVEIL_TTL_HOURS` (default 6). `POST /api/jobs/{job_id}/cleanup` removes a single job immediately.
- **No shell interpolation**: `ffmpeg`/`ffprobe` (including all subprocess invocation in the GPU pipeline) run with arg lists and `shell=False`; no user input ever reaches a command line. Never log secrets or auth headers — `crowdveil/logging_utils.py` redacts `token`/`secret`/`api_key`/`password`/`authorization`/`cookie` patterns and truncates anything else.
- **CORS**: same-origin serving only; no open CORS headers are set. If you expose the API cross-origin, set `allow_origins` explicitly via env config (see `config.py`).

---

## API reference

All routes are served by the Modal web function. **If `CROWDVEIL_API_KEY` is configured, every request must send `Authorization: Bearer <key>`.**

### `GET /api/health`
Returns `{ok, service}`.

### `POST /api/jobs` — upload & start Phase 1
`multipart/form-data`, single `file` field. Response `202`.
```json
{"job_id": "uuid", "status": "discovering", "message": "Phase 1 started"}
```
Possible errors: 400 (bad extension/signature), 413 (over upload cap), 503 (no GPU runner — local dev).

### `GET /api/jobs`
Returns `{jobs: [{job_id, status, created_at, filename, faces}]}` (max 50).

### `GET /api/jobs/{job_id}`
Full payload: status, probe metadata, entities (with thumbnails + timestamp ranges), unmatched faces, output metadata, selection.
```json
{
  "job_id": "uuid", "status": "discovered",
  "entities": [
    {"identity_id": "id_0001", "detection_count": 47, "avg_confidence": 0.87,
     "total_duration_sec": 12.4, "timestamps": [[0.0, 6.2]],
     "thumb_urls": [{"url": "/api/jobs/.../thumbs/id_0001/0.jpg", "frame": 12}],
     "tracklets": ["t0001"], "low_confidence": false, "flagged": false}
  ],
  "unmatched": [{"tracklet_id": "t0005", "detection_count": 3, ...}]
}
```

### `GET /api/jobs/{job_id}/status`
`{job_id, status, progress, failure_reason}` — lightweight polling payload.

### `GET /api/jobs/{job_id}/events`
Server-sent-events stream of `{status, progress}` events until the job reaches a terminal state (`completed`, `no_faces`, `failed`). The SPA falls back to polling `/status` if SSE is unavailable.

### `GET /api/jobs/{job_id}/thumbs/{identity_id}/{name}`
JPEG thumbnail of a cluster. Path traversal is rejected.

### `POST /api/jobs/{job_id}/merge`
Body: `{"ids": ["id_0001", "id_0002"]}` — merges cluster B into A. Re-writes `tracks.json` and entity metadata. Requires `status == discovered`.

### `POST /api/jobs/{job_id}/flag`
Body: `{"identity_id": "id_0001", "flag": true}` — flag a low-confidence/untrusted cluster (strict mode then blurs it).

### `POST /api/jobs/{job_id}/select`
Body: `{"mode": "selected"|"keep_one", "blur_ids": ["id_0001"], "keep_one_id": "id_0002", "blur_style": "gaussian"|"pixelate"|"mask", "strict": true}`
- `selected` mode: blurs exactly `blur_ids` (+ auto-blurred low-confidence/unmatched faces when `strict` is true).
- `keep_one` mode: keeps `keep_one_id` unblurred; blurs every other identity (plus unmatched/low-confidence tracklets by default, so the kept subject cannot leak).

Response: `{"status": "encoding", "selection": {...}}`. Requires `status == discovered`.

### `GET /api/jobs/{job_id}/output`
Streams the final MP4 (`video/mp4`, `Content-Disposition: attachment`). `?preview=1` serves it inline (`Content-Disposition: inline`) for the `<video>` preview. Supports `Range` requests → `206`. Returns `409` until the job is `completed`.

```bash
curl -L -O "https://<your-app>.modal.run/api/jobs/<job_id>/output"
```

### `POST /api/jobs/{job_id}/cleanup`
Deletes the job directory (upload, thumbnails, tracks, output). Returns `{"removed": true}`.

---

## Output encoding matrix

Applied to **post-rotation** dimensions (portrait phone videos handled correctly):

| Input condition | Output | Notes |
|---|---|---|
| ≤ 1080p AND ≤ 30 FPS | MP4, H.264, `yuv420p` | `h264_nvenc` (preferred) → `libx264` (fallback); `+faststart`; audio `copy` if MP4-compatible (AAC/MP3), else transcode to AAC |
| > 1080p OR > 30 FPS | MP4, AV1, `yuv420p` | `av1_nvenc` (preferred) → `libsvtav1` (fallback); `+faststart`; audio copy/AAC |

Rules:

- ≤ 1080p = `min(w,h) ≤ 1080 AND max(w,h) ≤ 1920 AND total ≤ 1920×1080`.
- ≤ 30 FPS = `fps ≤ 30.05` (NTSC `30000/1001 ≈ 29.97` is treated as ≤ 30).
- Inputs are never upscaled; HDR/10-bit is transcoded to `yuv420p` 8-bit for safe web playback.
- Odd dimensions are rounded up to even integers so `h264_nvenc` / `libsvtav1` never fail.
- VFR is converted to CFR at the average frame rate (documented limitation — sync is preserved to the average frame rate, not per-frame PTS).
- Rotation metadata (`Display Matrix`) is applied **before** width/height determination, so `3840×2160` and `2160×3840` are evaluated correctly for either orientation.

**Phase 1 → Phase 2 contract**

Phase 1 writes `tracks.json` (schema `crowdveil.tracks.v1`): per-tracklet `{id, identity_id, shot_index, detections: [[frame, box, conf], …], first_frame, last_frame, avg_confidence}`. Phase 2 decodes the original video, interpolates/pads boxes per frame (with gap tolerance), applies ROI blurs, and encodes — all without re-running detection or embeddings.

---

## Manual QA checklist (diverse containers)

Run `ffprobe` on input + output for each case:

- [ ] `.mp4` (H.264, 1080p, ≤ 30 fps) → output is H.264 MP4, `+faststart`, fast web startup
- [ ] `.mov` ProRes (HDR, odd dims) → output is even-dimensioned MP4, dims rounded to even
- [ ] `.mkv` H.265 10-bit → output is 8-bit `yuv420p` (no HDR washed-out or black crushed)
- [ ] `.webm` VP9 → output is MP4, audio transcoded to AAC
- [ ] `.avi` (legacy) → output is playable in Chromium
- [ ] `.flv` / `.m2ts` (TS) → valid container detection
- [ ] `.wmv` → accepted (extension-based) or cleanly rejected with a clear error
- [ ] `.mov` rotated portrait → dimensions in output are **portrait** (1080×1920), not landscape
- [ ] `.mp4` VFR (variable framerate) → output is CFR, A/V sync correct
- [ ] multi-shot video (cuts every 5–30 s) — no blur flicker across cuts; identities persist across cuts
- [ ] video with 0 faces → clean `no_faces` state + passthrough-export option
- [ ] video with 3+ identities overlapping in one frame — each face blurred correctly
- [ ] blur tracking for a face that reappears in later shots — same identity cluster (Re-ID)

---

## Project layout

```
app.py                  — Modal entry point (web + GPU functions + scheduled cleanup)
crowdveil/
  config.py             — env-driven configuration (limits, TTL, thresholds)
  logging_utils.py      — structured JSON logging, redaction, verbose toggle
  media.py              — ffprobe parsing, rotation, dimension normalization
  codec.py              — exact H.264 vs AV1 decision matrix
  blur.py               — ROI math (pad, kernels, pixelate blocks)
  select.py             — face selection logic (selected vs keep-one invert)
  tracking.py           — IoU, cosine similarity, cluster components
  jobs.py               — job store on Volume (status, progress, cleanup)
  validation.py         — extension / magic-byte / ffprobe validation
  pipeline.py           — GPU pipeline (Phase 1 discover + Phase 2 blur/encode)
  models.py             — YuNet + FaceNet wrappers (GPU)
  web.py                — FastAPI app factory (CPU orchestration)
  cli.py                — crowdveil CLI (probe, version)
web/index.html          — self-contained SPA
web/style.css
web/app.js
tests/                  — pytest suite (codec matrix, selection, validation, …)
pyproject.toml          — single source of truth for deps (base / ml / dev groups)
uv.lock                 — pinned lockfile (do NOT hand-edit)
Makefile                — sync / test / deploy / deploy-verbose
deploy.sh               — thin deploy wrapper (--verbose)
.python-version         — 3.11
.env.example            — config template (limits, TTL, thresholds)
```

---

## Stage-by-stage build

1. `uv lock` · `uv sync` — reproducible environment
2. `uv run pytest` — 6 test files (63 tests)
3. `uv run modal serve app.py` — local dev (ephemeral app; requires `modal token new`)
4. `uv run modal deploy app.py` — standard deploy
5. `VERBOSE_LOGGING=1 uv run modal deploy app.py` — verbose deploy (DEBUG logs, tags, tracebacks)

**Diagnostics on demand:** `uv run crowdveil probe <path-to-video>` prints effective dims + codec decision for any local file.

---

## Offline dev & weights

**Model weights are baked into the GPU image at build time** (Modal's builders
have full internet access; `curl` of the two GitHub-hosted files runs inside
the image with `test -s` as a hard failure check):

- YuNet detector: `face_detection_yunet_2023mar.onnx` (OpenCV Zoo, MIT)
- FaceNet embedder: `20180402-114759-vggface2.pt` (facenet-pytorch, MIT code)

On a fully offline dev box, the **test suite does not need the weights** (the
pipeline is tested with fake detectors/embedder injected via `discover(...)`;
only the Phase 2 encode step needs ffmpeg, which is only in the Modal image).
A local production-grade run requires both Modal credentials (`modal token new`)
and network access from Modal's image builders.

## Known limitations / next steps

- VFR → CFR conversion uses the average frame rate, not per-frame PTS.
- Rotation sign convention uses the ffprobe `Display Matrix` convention; embed sign-flipped content is documented in the flag-signed rotation section.
- Face detection stride = 1 (every frame) — tune via `CROWDVEIL_TRACK_IOU_THRESHOLD` / future env knob for throughput.
- SSE events are best-effort (fallback: `/status` polling).
- `.m4a` audio is rejected (audio-only).
- Thumbnails are a single representative crop per `thumbs/` entry; the merge endpoint copies thumbnails conservatively.
