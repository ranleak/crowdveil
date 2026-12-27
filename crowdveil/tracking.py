"""Tracklet utilities: IoU, cosine similarity, identity clustering.

Pure-Python on purpose: runs on both CPU and GPU images without a hard numpy
dependency (the embedding pipeline feeds in tensors but the math here is small).
"""

from __future__ import annotations


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two boxes in (x, y, w, h) form."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


def cosine(a: list[float], b: list[float]) -> float:
    # Defensive zero-length handling
    n = len(a)
    if n != len(b) or n == 0:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(n):
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na**0.5 * nb**0.5)


def cluster_tracklets(
    embeddings: list[list[float]],
    threshold: float,
) -> list[list[int]]:
    """Connected-components clustering over tracklets using cosine similarity.

    `embeddings` is a per-tracklet averaged embedding. Returns clusters as
    lists of tracklet indices, ordered by first member. Deterministic: sorted
    by (min tracklet index).
    """
    n = len(embeddings)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i in range(n):
        for j in range(i + 1, n):
            if cosine(embeddings[i], embeddings[j]) >= threshold:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    clusters = sorted(groups.values(), key=lambda ids: ids[0])
    return [sorted(g) for g in clusters]


def mean_embedding(embeddings: list[list[float]]) -> list[float]:
    if not embeddings:
        return []
    dim = len(embeddings[0])
    out = [0.0] * dim
    for emb in embeddings:
        if len(emb) != dim:
            continue
        for i in range(dim):
            out[i] += emb[i]
    denom = max(1, sum(1 for emb in embeddings if len(emb) == dim))
    return [v / denom for v in out]


def mean_box(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    if not boxes:
        return (0, 0, 0, 0)
    xs, ys, ws, hs = zip(*boxes)
    return (
        sum(xs) / len(boxes),
        sum(ys) / len(boxes),
        sum(ws) / len(boxes),
        sum(hs) / len(boxes),
    )


def active_frames(frame_range: tuple[int, int], gap: int, total_frames: int) -> range:
    """Frames where a tracklet (and its box-gap interpolation) applies."""
    s, e = frame_range
    e = min(e + gap, total_frames - 1)
    return range(max(0, s), max(0, min(total_frames - 1, e)) + 1)
