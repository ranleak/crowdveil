"""Blur kernel / box math.

Sizes scale relative to each face's pixel extent (with a floor) so large close-up
faces cannot leak — the effective blur radius grows with the face.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def max_side(self) -> int:
        return max(self.w, self.h)


def pad_box(x: int, y: int, w: int, h: int, pad_frac: float, frame_w: int, frame_h: int) -> Rect:
    """Expand a box by `pad_frac` of its size and clamp to the frame."""
    new_w = max(1, int(round(w * (1.0 + 2.0 * pad_frac))))
    new_h = max(1, int(round(h * (1.0 + 2.0 * pad_frac))))
    cx = x + w / 2.0
    cy = y + h / 2.0
    nx = int(round(cx - new_w / 2.0))
    ny = int(round(cy - new_h / 2.0))
    nx = min(frame_w - 1, max(0, nx))
    ny = min(frame_h - 1, max(0, ny))
    nw = min(new_w, frame_w - nx)
    nh = min(new_h, frame_h - ny)
    return Rect(nx, ny, max(1, nw), max(1, nh))


def gaussian_kernel(face_w: int, floor: int = 31) -> int:
    """Odd Gaussian kernel size relative to face width (floor 31)."""
    k = max(floor, int(round(face_w * 0.55)) | 1)
    return k if k % 2 == 1 else k + 1


def pixelate_cell(face_w: int, floor: int = 14) -> int:
    """Block size for pixelation/mosaic: relative to face width."""
    return max(floor, int(round(face_w * 0.18)))


def blur_strength(style: str, face_w: int) -> dict:
    style = style.lower()
    if style == "pixelate":
        return {"style": style, "cell": pixelate_cell(face_w)}
    if style == "mask":
        return {"style": style, "fill": (32, 32, 32)}
    return {"style": "gaussian", "kernel": gaussian_kernel(face_w), "sigma_x": 32.0}


def expand_box_px(box: tuple[int, int, int, int], pad_frac: float) -> tuple[int, int, int, int]:
    x, y, w, h = box
    new_w = int(round(w * (1.0 + 2.0 * pad_frac)))
    new_h = int(round(h * (1.0 + 2.0 * pad_frac)))
    cx = x + w // 2
    cy = y + h // 2
    return (cx - new_w // 2, cy - new_h // 2, new_w, new_h)
