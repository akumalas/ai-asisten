"""Chroma-key transparency, green despill, normalization, and manifest generator for Hana VTuber sprites.

Usage:
    backend\.venv\Scripts\python.exe scripts\process_sprites.py
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "assets" / "raw"
OUT_DIR = ROOT / "assets" / "sprites"
CANVAS_SIZE = 768
TARGET_CHAR_HEIGHT_RATIO = 0.90  # Relative to CANVAS_SIZE for idle_closed anchor

POSE_METADATA: Dict[str, Dict[str, str]] = {
    "idle_closed": {"label": "Idle (Netral)", "emotion": "neutral", "category": "base"},
    "idle_blink": {"label": "Berkedip", "emotion": "neutral", "category": "base"},
    "talk_half": {"label": "Bicara (Setengah)", "emotion": "talk", "category": "lipsync"},
    "talk_open": {"label": "Bicara (Terbuka)", "emotion": "talk", "category": "lipsync"},
    "wave_greet": {"label": "Melambai", "emotion": "wave", "category": "motion"},
    "thinking": {"label": "Berpikir", "emotion": "thinking", "category": "motion"},
    "happy_cheer": {"label": "Senang / Ceria", "emotion": "happy", "category": "motion"},
    "action_launch": {"label": "Menjalankan Aksi", "emotion": "action", "category": "motion"},
    "surprised": {"label": "Terkejut", "emotion": "surprised", "category": "motion"},
    "listening": {"label": "Mendengarkan", "emotion": "listening", "category": "motion"},
    "blush_avert": {"label": "Melengos Malu", "emotion": "blush_avert", "category": "blush"},
    "blush_red": {"label": "Merah Padam", "emotion": "blush_red", "category": "blush"},
    "blush_curt": {"label": "Ketus (Hmph!)", "emotion": "blush_curt", "category": "blush"},
    "blush_bashful": {"label": "Tersipu Manis", "emotion": "blush_bashful", "category": "blush"},
    "blush_surprised": {"label": "Kaget Salting", "emotion": "blush_surprised", "category": "blush"},
    "blush_embarrassed": {"label": "Malu Berat", "emotion": "blush_embarrassed", "category": "blush"},
    "blush_happy": {"label": "Senang Merona", "emotion": "blush_happy", "category": "blush"},
    "blush_nervous": {"label": "Panik Salting", "emotion": "blush_nervous", "category": "blush"},
    "blush_counter": {"label": "Marah Tsundere", "emotion": "blush_counter", "category": "blush"},
}


def sample_corner_bg(rgb: np.ndarray) -> np.ndarray:
    """Estimate chroma-key background RGB from the 4 image corners."""
    h, w, _ = rgb.shape
    patch = max(4, min(20, min(h, w) // 20))
    samples = np.concatenate(
        [
            rgb[:patch, :patch].reshape(-1, 3),
            rgb[:patch, w - patch :].reshape(-1, 3),
            rgb[h - patch :, :patch].reshape(-1, 3),
            rgb[h - patch :, w - patch :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples, axis=0).astype(np.float32)


def rgb_to_hsv_np(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert uint8/float RGB (0..255) array to H (0..360), S (0..1), V (0..1)."""
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    rm = mask & (cmax == r)
    gm = mask & (cmax == g)
    bm = mask & (cmax == b)

    h[rm] = (60.0 * ((g[rm] - b[rm]) / delta[rm])) % 360.0
    h[gm] = 60.0 * ((b[gm] - r[gm]) / delta[gm] + 2.0)
    h[bm] = 60.0 * ((r[bm] - g[bm]) / delta[bm] + 4.0)

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return h, s, v


def remove_chroma_green(img: Image.Image) -> Image.Image:
    """Cleanly remove solid green chroma-key background with border flood-fill + HSV mask + despill."""
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[..., :3]
    rgb_f = rgb.astype(np.float32)
    h, w, _ = rgb.shape

    bg_rgb = sample_corner_bg(rgb_f)
    dist_bg = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=2)

    hue, sat, val = rgb_to_hsv_np(rgb_f)
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    green_dom = g - np.maximum(r, b)

    # Candidate background pixels: green-screen hue/dominance OR close to sampled corner color
    is_green_hue = (hue >= 72.0) & (hue <= 168.0) & (sat >= 0.22) & (val >= 0.16) & (green_dom > 18.0)
    is_bg_candidate = is_green_hue | (dist_bg < 72.0) | ((hue >= 65.0) & (hue <= 175.0) & (green_dom > 45.0))

    # Flood-fill from all 4 image edges to protect any interior details from accidental keying
    visited = np.zeros((h, w), dtype=bool)
    queue = deque()

    def push_if_bg(y: int, x: int) -> None:
        if not visited[y, x] and is_bg_candidate[y, x]:
            visited[y, x] = True
            queue.append((y, x))

    for x in range(w):
        push_if_bg(0, x)
        push_if_bg(h - 1, x)
    for y in range(h):
        push_if_bg(y, 0)
        push_if_bg(y, w - 1)

    while queue:
        cy, cx = queue.popleft()
        if cy > 0:
            push_if_bg(cy - 1, cx)
        if cy < h - 1:
            push_if_bg(cy + 1, cx)
        if cx > 0:
            push_if_bg(cy, cx - 1)
        if cx < w - 1:
            push_if_bg(cy, cx + 1)

    # Also catch enclosed green-screen gaps (e.g., between bent arm & torso, hair curls)
    # Only if strongly pure chroma-key green so character colors are never touched.
    enclosed_pure_green = (hue >= 88.0) & (hue <= 152.0) & (sat >= 0.45) & (val >= 0.28) & (green_dom > 55.0)
    bg_mask = visited | enclosed_pure_green

    # Compute soft alpha with smooth ramp along edges
    alpha = np.where(bg_mask, 0.0, 255.0).astype(np.float32)

    # Create a boundary band around removed background pixels for soft feathering & despill
    bg_img = Image.fromarray(bg_mask.astype(np.uint8) * 255, mode="L")
    dilated_bg_1 = np.array(bg_img.filter(ImageFilter.MaxFilter(3))) > 127
    dilated_bg_3 = np.array(bg_img.filter(ImageFilter.MaxFilter(7))) > 127
    edge_inner = dilated_bg_1 & (~bg_mask)
    edge_outer = dilated_bg_3 & (~bg_mask)

    # Softly reduce alpha on greenish fringe pixels touching the background
    fringe_green = edge_outer & (green_dom > 8.0) & (hue >= 60.0) & (hue <= 180.0)
    fade = np.clip(1.0 - (green_dom - 8.0) / 85.0, 0.0, 1.0)
    alpha[fringe_green] = np.minimum(alpha[fringe_green], fade[fringe_green] * 255.0)

    # Strong green-spill suppression on boundary pixels and mild global despill for green bounce
    out_rgb = rgb_f.copy()
    rb_avg = (r + b) * 0.5
    rb_max = np.maximum(r, b)

    # Outer band (within ~3px of edge): clamp excess green hard
    spill_target_outer = np.minimum(g, np.maximum(rb_avg, rb_max * 0.96))
    green_edge_mask = edge_outer & (g > rb_avg)
    out_rgb[..., 1][green_edge_mask] = (
        0.15 * g[green_edge_mask] + 0.85 * spill_target_outer[green_edge_mask]
    )

    # Inner 1px edge: complete despill + slight darkening to avoid glowing white halo
    green_inner_mask = edge_inner & (g > rb_avg)
    out_rgb[..., 1][green_inner_mask] = np.minimum(g[green_inner_mask], rb_avg[green_inner_mask])

    # Any pixel whose hue is still distinctly green anywhere near edges gets gentle despill
    soft_spill = (hue >= 68.0) & (hue <= 170.0) & (green_dom > 12.0) & (~bg_mask)
    out_rgb[..., 1][soft_spill] = np.minimum(
        out_rgb[..., 1][soft_spill],
        0.3 * out_rgb[..., 1][soft_spill] + 0.7 * rb_avg[soft_spill],
    )

    # Light 1px alpha feather only on edge band to smooth staircase pixels
    alpha_img = Image.fromarray(np.clip(alpha, 0, 255).astype(np.uint8), mode="L")
    alpha_blur = np.array(alpha_img.filter(ImageFilter.GaussianBlur(radius=0.65)), dtype=np.float32)
    final_alpha = np.where(dilated_bg_1, np.minimum(alpha, alpha_blur), alpha)
    final_alpha[bg_mask] = 0.0

    # Zero RGB on completely transparent pixels for cleaner compression & mipmapping
    zero_mask = final_alpha < 2.0
    final_alpha[zero_mask] = 0.0
    out_rgb[zero_mask] = 0.0

    result = np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), np.clip(final_alpha, 0, 255).astype(np.uint8)])
    return Image.fromarray(result, mode="RGBA")


def get_bbox_alpha(img: Image.Image, threshold: int = 16) -> Tuple[int, int, int, int]:
    alpha = np.array(img.getchannel("A"))
    ys, xs = np.where(alpha > threshold)
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, img.width, img.height)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def normalize_to_canvas(img: Image.Image, scale_factor: float) -> Image.Image:
    """Crop tightly to character alpha bounds, scale uniformly, align bottom-center on CANVAS_SIZE."""
    bbox = get_bbox_alpha(img)
    cropped = img.crop(bbox)
    new_w = max(1, int(round(cropped.width * scale_factor)))
    new_h = max(1, int(round(cropped.height * scale_factor)))

    # Clamp width/height safely inside canvas if an expressive pose reaches wide/high
    max_w = CANVAS_SIZE - 24
    max_h = CANVAS_SIZE - 16
    if new_w > max_w or new_h > max_h:
        fit = min(max_w / new_w, max_h / new_h)
        new_w = max(1, int(round(new_w * fit)))
        new_h = max(1, int(round(new_h * fit)))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (CANVAS_SIZE, CANVAS_SIZE), (0, 0, 0, 0))
    paste_x = (CANVAS_SIZE - new_w) // 2
    paste_y = CANVAS_SIZE - new_h
    canvas.paste(resized, (paste_x, paste_y), resized)
    return canvas


def build_tray_icon(anchor_rgba: Image.Image, out_path: Path) -> None:
    """Crop Hana's face from the idle_closed sprite to create a crisp 64x64 tray icon."""
    bbox = get_bbox_alpha(anchor_rgba)
    x0, y0, x1, y1 = bbox
    char_h = y1 - y0
    char_w = x1 - x0
    cx = (x0 + x1) // 2
    face_size = int(min(char_w * 0.72, char_h * 0.42))
    half = max(32, face_size // 2)
    top = max(0, y0 + int(char_h * 0.04))
    crop_box = (
        max(0, cx - half),
        top,
        min(anchor_rgba.width, cx + half),
        min(anchor_rgba.height, top + face_size),
    )
    face = anchor_rgba.crop(crop_box)
    # Soft circular pastel background badge so icon pops in both dark & light taskbars
    badge = Image.new("RGBA", (face.width, face.height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)
    draw.ellipse((0, 0, face.width - 1, face.height - 1), fill=(255, 240, 235, 255), outline=(255, 138, 128, 255), width=max(2, face.width // 24))
    badge.alpha_composite(face)
    icon = badge.resize((64, 64), Image.Resampling.LANCZOS)
    icon.save(out_path, "PNG")


def build_preview_grid(sprites: List[Tuple[str, Image.Image]], out_path: Path) -> None:
    """Composite all transparent sprites over a dark checkerboard grid for visual QC."""
    if not sprites:
        return
    cols = 5
    rows = (len(sprites) + cols - 1) // cols
    cell = 280
    pad = 16
    header = 28
    grid_w = cols * cell + (cols + 1) * pad
    grid_h = rows * (cell + header) + (rows + 1) * pad

    bg = Image.new("RGBA", (grid_w, grid_h), (24, 26, 36, 255))
    draw = ImageDraw.Draw(bg)
    sq = 20

    for idx, (name, sp) in enumerate(sprites):
        r = idx // cols
        c = idx % cols
        ox = pad + c * (cell + pad)
        oy = pad + r * (cell + header + pad)

        # Checkerboard behind sprite to reveal any halo or leftover green
        for cy in range(0, cell, sq):
            for cx in range(0, cell, sq):
                color = (42, 46, 62, 255) if ((cx // sq + cy // sq) % 2 == 0) else (62, 68, 88, 255)
                draw.rectangle((ox + cx, oy + cy, ox + min(cx + sq, cell), oy + min(cy + sq, cell)), fill=color)

        thumb = sp.resize((cell, cell), Image.Resampling.LANCZOS)
        bg.alpha_composite(thumb, (ox, oy))
        draw.rectangle((ox, oy, ox + cell, oy + cell), outline=(120, 140, 180, 160), width=1)
        draw.text((ox + 6, oy + cell + 6), name, fill=(235, 240, 255, 255))

    bg.convert("RGB").save(out_path, "PNG")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(RAW_DIR.glob("*.png"))
    if not raw_files:
        print(f"ERROR: No PNG files found in {RAW_DIR}", file=sys.stderr)
        return 1

    print(f"Processing {len(raw_files)} raw sprites from {RAW_DIR}...")
    keyed: Dict[str, Image.Image] = {}
    for path in raw_files:
        name = path.stem
        img = Image.open(path)
        keyed[name] = remove_chroma_green(img)
        print(f"  [keyed] {name} ({img.width}x{img.height})")

    # Compute uniform scale from idle_closed anchor so proportions match across all poses
    anchor_name = "idle_closed" if "idle_closed" in keyed else raw_files[0].stem
    anchor_bbox = get_bbox_alpha(keyed[anchor_name])
    anchor_h = max(1, anchor_bbox[3] - anchor_bbox[1])
    base_scale = (CANVAS_SIZE * TARGET_CHAR_HEIGHT_RATIO) / anchor_h
    print(f"Anchor: {anchor_name}, height={anchor_h}px, scale={base_scale:.4f}")

    ordered_names = [n for n in POSE_METADATA if n in keyed] + [n for n in keyed if n not in POSE_METADATA]
    manifest_poses = []
    preview_items: List[Tuple[str, Image.Image]] = []

    for name in ordered_names:
        # Normalize each blush_* sprite to the exact same visual height as idle_closed so poses never jump in size
        if name.startswith("blush_"):
            sp_bbox = get_bbox_alpha(keyed[name])
            sp_h = max(1, sp_bbox[3] - sp_bbox[1])
            sp_scale = (CANVAS_SIZE * TARGET_CHAR_HEIGHT_RATIO) / sp_h
        else:
            sp_scale = base_scale
        norm = normalize_to_canvas(keyed[name], sp_scale)
        out_file = OUT_DIR / f"{name}.png"
        norm.save(out_file, "PNG")
        meta = POSE_METADATA.get(name, {"label": name, "emotion": "custom", "category": "custom"})
        manifest_poses.append(
            {
                "id": name,
                "file": f"/sprites/{name}.png",
                "label": meta["label"],
                "emotion": meta["emotion"],
                "category": meta["category"],
            }
        )
        preview_items.append((name, norm))
        print(f"  [saved] {out_file.name}")

        if name == anchor_name:
            tray_path = OUT_DIR / "tray_icon.png"
            build_tray_icon(norm, tray_path)
            print(f"  [saved] {tray_path.name}")

    manifest = {
        "character": "Akeno",
        "canvas_size": CANVAS_SIZE,
        "default_pose": anchor_name,
        "poses": manifest_poses,
    }
    manifest_path = OUT_DIR / "sprites.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [saved] {manifest_path.name}")

    preview_path = OUT_DIR / "_preview_grid.png"
    build_preview_grid(preview_items, preview_path)
    print(f"  [saved] {preview_path.name}")
    print("Done!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
