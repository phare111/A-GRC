"""Visual intervention operators: MOVE, ERASE, and COMPARE."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Point = Tuple[float, float]
Box = Tuple[float, float, float, float]

_MOVE_DIRECTIONS: Tuple[Tuple[float, float], ...] = (
    (-1.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
    (1.0, -1.0),
)


def compute_offcenter_crop_box(
    anchor: Point,
    scale: float = 0.50,
    direction_idx: int = 0,
    margin: float = 0.50,
) -> Box:
    """Compute a context-preserving off-center crop window [x0, y0, x1, y1] of side `scale`."""
    ax, ay = anchor
    s = max(0.30, min(0.85, scale))

    x0_min = max(0.0, ax - (1.0 - margin) * s)
    x0_max = min(1.0 - s, ax - margin * s)
    y0_min = max(0.0, ay - (1.0 - margin) * s)
    y0_max = min(1.0 - s, ay - margin * s)

    if x0_min > x0_max:
        x0_min = x0_max = max(0.0, min(1.0 - s, ax - 0.5 * s))
    if y0_min > y0_max:
        y0_min = y0_max = max(0.0, min(1.0 - s, ay - 0.5 * s))

    dx_pref, dy_pref = _MOVE_DIRECTIONS[direction_idx % len(_MOVE_DIRECTIONS)]
    candidates = [
        (x0_min, y0_min),
        (x0_min, y0_max),
        (x0_max, y0_min),
        (x0_max, y0_max),
    ]

    best_origin = candidates[0]
    best_score = -1e9
    for x0, y0 in candidates:
        u = (ax - x0) / s
        v = (ay - y0) / s
        disp_screen = ((u - ax) ** 2 + (v - ay) ** 2) ** 0.5
        disp_center = ((u - 0.5) ** 2 + (v - 0.5) ** 2) ** 0.5
        align = (u - 0.5) * dx_pref + (v - 0.5) * dy_pref
        score = disp_screen + 0.8 * disp_center + 0.25 * align
        if score > best_score:
            best_score = score
            best_origin = (x0, y0)

    x0, y0 = best_origin
    return (x0, y0, x0 + s, y0 + s)


def apply_move(image: Image.Image, crop_box: Box) -> Tuple[Image.Image, Box]:
    """Crop the screenshot and return (cropped_image, exact_pixel_aligned_box)."""
    w, h = image.size
    x0, y0, x1, y1 = crop_box
    px0 = max(0, min(w - 1, int(round(x0 * w))))
    py0 = max(0, min(h - 1, int(round(y0 * h))))
    px1 = max(px0 + 1, min(w, int(round(x1 * w))))
    py1 = max(py0 + 1, min(h, int(round(y1 * h))))

    exact_box: Box = (px0 / w, py0 / h, px1 / w, py1 / h)
    return image.crop((px0, py0, px1, py1)), exact_box


def map_point_from_crop(view_point: Point, crop_box: Box) -> Point:
    """Inverse-map a normalized crop-space coordinate back to full-screen [0, 1]^2."""
    x0, y0, x1, y1 = crop_box
    vx, vy = view_point
    ox = max(0.0, min(1.0, x0 + vx * (x1 - x0)))
    oy = max(0.0, min(1.0, y0 + vy * (y1 - y0)))
    return (ox, oy)


def compute_erase_box(anchor: Point, radius: float) -> Box:
    """Compute normalized local patch [x1, y1, x2, y2] of half-width `radius` around `anchor`."""
    r = max(0.01, min(0.25, radius))
    cx, cy = anchor
    return (
        max(0.0, cx - r),
        max(0.0, cy - r),
        min(1.0, cx + r),
        min(1.0, cy + r),
    )


def apply_erase(image: Image.Image, anchor: Point, radius: float) -> Tuple[Image.Image, Box]:
    """Neutralize local pixels around `anchor` using surrounding border-ring median color."""
    w, h = image.size
    x1, y1, x2, y2 = compute_erase_box(anchor, radius)
    px1 = max(0, min(w - 1, int(round(x1 * w))))
    py1 = max(0, min(h - 1, int(round(y1 * h))))
    px2 = max(px1 + 1, min(w, int(round(x2 * w))))
    py2 = max(py1 + 1, min(h, int(round(y2 * h))))

    arr = np.array(image.convert("RGB"), copy=True)

    pad = max(4, int(round(0.01 * min(w, h))))
    bx1, by1 = max(0, px1 - pad), max(0, py1 - pad)
    bx2, by2 = min(w, px2 + pad), min(h, py2 + pad)
    ring_pixels = []
    if by1 < py1:
        ring_pixels.append(arr[by1:py1, bx1:bx2].reshape(-1, 3))
    if py2 < by2:
        ring_pixels.append(arr[py2:by2, bx1:bx2].reshape(-1, 3))
    if bx1 < px1:
        ring_pixels.append(arr[py1:py2, bx1:px1].reshape(-1, 3))
    if px2 < bx2:
        ring_pixels.append(arr[py1:py2, px2:bx2].reshape(-1, 3))

    if ring_pixels:
        fill_color = np.median(np.concatenate(ring_pixels, axis=0), axis=0).astype(np.uint8)
    else:
        fill_color = np.array([128, 128, 128], dtype=np.uint8)

    arr[py1:py2, px1:px2] = fill_color
    out = Image.fromarray(arr)

    seam_box = (max(0, px1 - 2), max(0, py1 - 2), min(w, px2 + 2), min(h, py2 + 2))
    seam_patch = out.crop(seam_box).filter(ImageFilter.GaussianBlur(radius=1.5))
    out.paste(seam_patch, seam_box)

    exact_box: Box = (px1 / w, py1 / h, px2 / w, py2 / h)
    return out, exact_box


def build_compare_image(
    image: Image.Image,
    pt_a: Point,
    pt_b: Point,
    patch_scale: float = 0.24,
) -> Image.Image:
    """Build a side-by-side zoomed comparison image (Option A red left vs. Option B blue right)."""
    w, h = image.size
    pw = max(64, int(round(w * patch_scale)))
    ph = max(64, int(round(h * patch_scale)))

    def _crop_and_mark(pt: Point, color: Tuple[int, int, int]) -> Image.Image:
        cx, cy = int(round(pt[0] * w)), int(round(pt[1] * h))
        x0 = max(0, min(w - pw, cx - pw // 2))
        y0 = max(0, min(h - ph, cy - ph // 2))
        patch = image.crop((x0, y0, x0 + pw, y0 + ph)).convert("RGB")
        draw = ImageDraw.Draw(patch)
        lx, ly = cx - x0, cy - y0
        r = max(10, int(round(0.045 * min(pw, ph))))
        lw = max(2, int(round(0.008 * min(pw, ph))))
        draw.ellipse((lx - r, ly - r, lx + r, ly + r), outline=color, width=lw)
        dot = max(2, lw)
        draw.ellipse((lx - dot, ly - dot, lx + dot, ly + dot), fill=color)
        return patch

    left = _crop_and_mark(pt_a, (230, 35, 35))
    right = _crop_and_mark(pt_b, (35, 95, 235))
    div = 4
    canvas = Image.new("RGB", (pw * 2 + div, ph), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (pw + div, 0))
    return canvas
