"""Create cute anime-chibi starter sprites for Hana on solid #00FF00 green background.

This allows testing the entire chroma-key pipeline, lip-sync, blinking, pose studio,
and transparent Electron desktop overlay immediately while waiting to swap in full
Nano Banana generated artwork via scripts/generate_sprites_gemini.py or assets/raw/.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "assets" / "raw"

# High-res draw canvas, then downsampled 2x for crisp anti-aliased anime linework
W, H = 1024, 1024
CHROMA_GREEN = (0, 255, 0)

# Hana palette — STRICTLY ZERO green colors
OUTLINE = (72, 42, 36)
HAIR_DARK = (98, 56, 40)
HAIR_MAIN = (146, 88, 58)
HAIR_LIGHT = (196, 134, 92)
SKIN = (255, 232, 218)
SKIN_SHADOW = (242, 200, 182)
BLUSH = (255, 166, 166)
EYE_DARK = (140, 74, 22)
EYE_AMBER = (240, 162, 52)
EYE_GOLD = (255, 216, 112)
HOODIE_CREAM = (252, 244, 232)
HOODIE_SHADOW = (228, 214, 198)
SKY_BLUE = (130, 192, 244)
SKY_DARK = (86, 146, 206)
SHIRT_WHITE = (255, 255, 255)
NAVY = (44, 58, 96)
CORAL = (255, 120, 108)
CORAL_DARK = (218, 84, 78)
STAR_GOLD = (255, 214, 96)
HP_WHITE = (248, 245, 246)


def draw_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_outer: float, r_inner: float, fill, outline=None, width=2):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    draw.polygon(pts, fill=fill, outline=outline)
    if outline and width > 1:
        draw.line(pts + [pts[0]], fill=outline, width=width, joint="curve")


def draw_hand(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float = 34):
    draw.ellipse((cx - r, cy - r * 0.92, cx + r, cy + r * 0.92), fill=SKIN, outline=OUTLINE, width=6)
    # Soft rosy palm tint
    draw.ellipse((cx - r * 0.55, cy - r * 0.2, cx + r * 0.55, cy + r * 0.55), fill=(255, 216, 204))


def draw_sleeve_arm(
    draw: ImageDraw.ImageDraw,
    shoulder: Tuple[float, float],
    hand: Tuple[float, float],
    thickness: float = 68,
    draw_fingers: bool = False,
    pointing: bool = False,
):
    sx, sy = shoulder
    hx, hy = hand
    dx, dy = hx - sx, hy - sy
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    w1 = thickness * 0.52
    w2 = thickness * 0.44

    # Sleeve body (cream)
    mx = sx + dx * 0.80
    my = sy + dy * 0.80
    poly = [
        (sx + nx * w1, sy + ny * w1),
        (mx + nx * w2, my + ny * w2),
        (mx - nx * w2, my - ny * w2),
        (sx - nx * w1, sy - ny * w1),
    ]
    draw.polygon(poly, fill=HOODIE_CREAM)
    draw.line(poly + [poly[0]], fill=OUTLINE, width=6, joint="curve")

    # Sky-blue cuff band
    cx0 = sx + dx * 0.72
    cy0 = sy + dy * 0.72
    cuff = [
        (cx0 + nx * (w2 + 4), cy0 + ny * (w2 + 4)),
        (mx + nx * (w2 + 3), my + ny * (w2 + 3)),
        (mx - nx * (w2 + 3), my - ny * (w2 + 3)),
        (cx0 - nx * (w2 + 4), cy0 - ny * (w2 + 4)),
    ]
    draw.polygon(cuff, fill=SKY_BLUE)
    draw.line(cuff + [cuff[0]], fill=OUTLINE, width=6, joint="curve")

    # Cute anime hand
    draw_hand(draw, hx, hy, r=32)
    if pointing:
        # Raised index finger pointing up-right
        draw.line((hx + 4, hy - 14, hx + 28, hy - 68), fill=OUTLINE, width=22)
        draw.line((hx + 4, hy - 14, hx + 28, hy - 68), fill=SKIN, width=12)
        draw.ellipse((hx + 20, hy - 78, hx + 38, hy - 60), fill=SKIN, outline=OUTLINE, width=4)
    elif draw_fingers:
        # Open waving hand fingers
        for ang_deg, flen in [(-55, 42), (-25, 50), (0, 52), (25, 46)]:
            rad = math.radians(ang_deg - 90)
            fx = hx + math.cos(rad) * flen
            fy = hy + math.sin(rad) * flen
            draw.line((hx + math.cos(rad) * 14, hy + math.sin(rad) * 14, fx, fy), fill=OUTLINE, width=20)
            draw.line((hx + math.cos(rad) * 14, hy + math.sin(rad) * 14, fx, fy), fill=SKIN, width=11)


def draw_eyes(draw: ImageDraw.ImageDraw, cx: float, ey: float, mode: str = "open"):
    spacing = 82
    for side in (-1, 1):
        ex = cx + side * spacing
        if mode == "blink":
            # Soft gentle closed smile arc
            draw.arc((ex - 36, ey - 10, ex + 36, ey + 24), start=10, end=170, fill=OUTLINE, width=8)
            # Eyelash flick
            draw.line((ex + side * 32, ey + 6, ex + side * 44, ey + 1), fill=OUTLINE, width=6)
        elif mode == "happy":
            # Joyful curved ^ ^ eyes
            draw.arc((ex - 38, ey - 22, ex + 38, ey + 36), start=195, end=345, fill=OUTLINE, width=10)
        elif mode in ("open", "surprised", "up"):
            ew = 38 if mode != "surprised" else 42
            eh = 44 if mode != "surprised" else 50
            # Sclera
            draw.ellipse((ex - ew, ey - eh, ex + ew, ey + eh), fill=SHIRT_WHITE, outline=OUTLINE, width=5)
            # Iris offset (glancing up for thinking)
            iy_off = -10 if mode == "up" else 2
            ix_off = 6 if mode == "up" else 0
            ir = 28 if mode != "surprised" else 24
            draw.ellipse((ex + ix_off - ir, ey + iy_off - ir * 1.12, ex + ix_off + ir, ey + iy_off + ir * 1.12), fill=EYE_AMBER, outline=EYE_DARK, width=4)
            # Upper iris dark shade
            draw.chord((ex + ix_off - ir, ey + iy_off - ir * 1.12, ex + ix_off + ir, ey + iy_off + ir * 0.4), start=180, end=360, fill=EYE_DARK)
            # Lower golden crescent
            draw.chord((ex + ix_off - ir * 0.72, ey + iy_off, ex + ix_off + ir * 0.72, ey + iy_off + ir * 0.95), start=0, end=180, fill=EYE_GOLD)
            # Pupil
            draw.ellipse((ex + ix_off - 11, ey + iy_off - 13, ex + ix_off + 11, ey + iy_off + 13), fill=OUTLINE)
            # Crisp anime catchlights
            draw.ellipse((ex + ix_off - 18, ey + iy_off - 24, ex + ix_off - 2, ey + iy_off - 8), fill=SHIRT_WHITE)
            draw.ellipse((ex + ix_off + 8, ey + iy_off + 6, ex + ix_off + 18, ey + iy_off + 16), fill=SHIRT_WHITE)
            # Upper thick eyelash
            draw.arc((ex - ew - 4, ey - eh - 4, ex + ew + 4, ey + eh), start=188, end=352, fill=OUTLINE, width=10)

        # Eyebrows
        by = ey - 62 if mode != "surprised" else ey - 74
        draw.arc((ex - 26, by - 8, ex + 26, by + 16), start=195, end=345, fill=HAIR_DARK, width=5)


def draw_mouth(draw: ImageDraw.ImageDraw, cx: float, my: float, mode: str = "smile"):
    if mode == "smile":
        draw.arc((cx - 24, my - 16, cx + 24, my + 16), start=15, end=165, fill=OUTLINE, width=5)
    elif mode == "talk_half":
        draw.chord((cx - 22, my - 8, cx + 22, my + 24), start=0, end=180, fill=CORAL_DARK, outline=OUTLINE, width=5)
        draw.chord((cx - 12, my + 6, cx + 12, my + 22), start=0, end=180, fill=CORAL)
    elif mode == "talk_open":
        draw.chord((cx - 30, my - 12, cx + 30, my + 38), start=0, end=180, fill=CORAL_DARK, outline=OUTLINE, width=5)
        draw.chord((cx - 18, my + 10, cx + 18, my + 35), start=0, end=180, fill=CORAL)
        # Cute top teeth edge
        draw.rectangle((cx - 20, my - 10, cx + 20, my - 2), fill=SHIRT_WHITE)
    elif mode == "happy_laugh":
        draw.chord((cx - 34, my - 14, cx + 34, my + 42), start=0, end=180, fill=CORAL_DARK, outline=OUTLINE, width=5)
        draw.chord((cx - 20, my + 12, cx + 20, my + 38), start=0, end=180, fill=CORAL)
    elif mode == "surprised_o":
        draw.ellipse((cx - 14, my - 6, cx + 14, my + 24), fill=CORAL_DARK, outline=OUTLINE, width=5)
    elif mode == "thinking_dot":
        draw.arc((cx - 10, my - 4, cx + 16, my + 12), start=20, end=170, fill=OUTLINE, width=5)
    elif mode == "action_grin":
        draw.chord((cx - 26, my - 10, cx + 26, my + 28), start=0, end=180, fill=CORAL_DARK, outline=OUTLINE, width=5)
        draw.chord((cx - 14, my + 8, cx + 14, my + 25), start=0, end=180, fill=CORAL)


def render_pose(pose_name: str) -> Image.Image:
    # Draw character on a transparent layer, then tilt/translate for pose variety, finally composite onto #00FF00
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = W // 2
    head_cy = 370

    # Subtle head/body offset depending on pose
    tilt_deg = 0.0
    if pose_name == "thinking":
        tilt_deg = -4.5
    elif pose_name == "listening":
        tilt_deg = 3.5

    # ---- Back Hair ----
    d.rounded_rectangle((cx - 210, head_cy - 175, cx + 210, head_cy + 270), radius=155, fill=HAIR_DARK, outline=OUTLINE, width=7)
    d.rounded_rectangle((cx - 196, head_cy - 165, cx + 196, head_cy + 240), radius=140, fill=HAIR_MAIN)
    # Soft hair curl flares
    d.ellipse((cx - 236, head_cy + 90, cx - 125, head_cy + 255), fill=HAIR_MAIN, outline=OUTLINE, width=6)
    d.ellipse((cx + 125, head_cy + 90, cx + 236, head_cy + 255), fill=HAIR_MAIN, outline=OUTLINE, width=6)

    # ---- Torso / Hoodie ----
    body_top = 565
    # Shoulders & cream hoodie body
    d.rounded_rectangle((cx - 195, body_top, cx + 195, H - 55), radius=110, fill=HOODIE_CREAM, outline=OUTLINE, width=7)
    # Sky-blue hood collar behind neck
    d.ellipse((cx - 175, body_top - 48, cx + 175, body_top + 115), fill=SKY_BLUE, outline=OUTLINE, width=7)
    # Inner white collared shirt
    d.polygon([(cx - 88, body_top - 10), (cx + 88, body_top - 10), (cx + 68, H - 65), (cx - 68, H - 65)], fill=SHIRT_WHITE, outline=OUTLINE, width=6)
    # Zipper stripes along open hoodie sides
    d.line((cx - 84, body_top + 20, cx - 72, H - 65), fill=SKY_DARK, width=10)
    d.line((cx + 84, body_top + 20, cx + 72, H - 65), fill=SKY_DARK, width=10)
    # Cute shirt collar flaps
    d.polygon([(cx - 52, body_top - 8), (cx - 4, body_top + 38), (cx - 72, body_top + 52)], fill=SHIRT_WHITE, outline=OUTLINE, width=5)
    d.polygon([(cx + 52, body_top - 8), (cx + 4, body_top + 38), (cx + 72, body_top + 52)], fill=SHIRT_WHITE, outline=OUTLINE, width=5)
    # Navy & coral ribbon tie
    d.polygon([(cx - 12, body_top + 36), (cx - 56, body_top + 18), (cx - 48, body_top + 74)], fill=NAVY, outline=OUTLINE, width=4)
    d.polygon([(cx + 12, body_top + 36), (cx + 56, body_top + 18), (cx + 48, body_top + 74)], fill=NAVY, outline=OUTLINE, width=4)
    d.polygon([(cx - 14, body_top + 52), (cx - 34, body_top + 128), (cx - 4, body_top + 114)], fill=CORAL, outline=OUTLINE, width=4)
    d.polygon([(cx + 14, body_top + 52), (cx + 34, body_top + 128), (cx + 4, body_top + 114)], fill=CORAL, outline=OUTLINE, width=4)
    d.ellipse((cx - 18, body_top + 24, cx + 18, body_top + 58), fill=CORAL, outline=OUTLINE, width=4)

    # Neck
    d.rounded_rectangle((cx - 34, body_top - 64, cx + 34, body_top + 18), radius=20, fill=SKIN, outline=OUTLINE, width=6)
    d.ellipse((cx - 30, body_top - 60, cx + 30, body_top - 24), fill=SKIN_SHADOW)

    # Wireless white & coral headphones around neck
    d.arc((cx - 108, body_top - 42, cx + 108, body_top + 88), start=15, end=165, fill=OUTLINE, width=22)
    d.arc((cx - 108, body_top - 42, cx + 108, body_top + 88), start=15, end=165, fill=HP_WHITE, width=12)
    for s in (-1, 1):
        hx = cx + s * 86
        hy = body_top + 58
        d.ellipse((hx - 34, hy - 42, hx + 34, hy + 42), fill=HP_WHITE, outline=OUTLINE, width=6)
        d.ellipse((hx - 18, hy - 22, hx + 18, hy + 22), fill=CORAL, outline=OUTLINE, width=4)

    # ---- Head ----
    head_box = (cx - 172, head_cy - 165, cx + 172, head_cy + 158)
    d.ellipse(head_box, fill=SKIN, outline=OUTLINE, width=7)

    # Subtle anime rosy cheeks
    d.ellipse((cx - 126, head_cy + 34, cx - 64, head_cy + 68), fill=BLUSH)
    d.ellipse((cx + 64, head_cy + 34, cx + 126, head_cy + 68), fill=BLUSH)

    # ---- Eyes & Mouth per pose ----
    eye_mode = "open"
    mouth_mode = "smile"
    if pose_name == "idle_blink":
        eye_mode, mouth_mode = "blink", "smile"
    elif pose_name == "talk_half":
        eye_mode, mouth_mode = "open", "talk_half"
    elif pose_name == "talk_open":
        eye_mode, mouth_mode = "open", "talk_open"
    elif pose_name == "wave_greet":
        eye_mode, mouth_mode = "open", "talk_open"
    elif pose_name == "thinking":
        eye_mode, mouth_mode = "up", "thinking_dot"
    elif pose_name == "happy_cheer":
        eye_mode, mouth_mode = "happy", "happy_laugh"
    elif pose_name == "action_launch":
        eye_mode, mouth_mode = "open", "action_grin"
    elif pose_name == "surprised":
        eye_mode, mouth_mode = "surprised", "surprised_o"
    elif pose_name == "listening":
        eye_mode, mouth_mode = "open", "smile"

    draw_eyes(d, cx, head_cy + 12, mode=eye_mode)
    draw_mouth(d, cx, head_cy + 90, mode=mouth_mode)

    # ---- Front Hair Bangs ----
    d.chord((cx - 186, head_cy - 196, cx + 186, head_cy - 12), start=180, end=360, fill=HAIR_MAIN, outline=OUTLINE, width=7)
    # Soft glossy highlight arc
    d.arc((cx - 125, head_cy - 142, cx + 125, head_cy - 48), start=200, end=340, fill=HAIR_LIGHT, width=18)
    # Layered bang triangles
    bangs = [
        [(cx - 170, head_cy - 92), (cx - 125, head_cy + 2), (cx - 88, head_cy - 86)],
        [(cx - 102, head_cy - 98), (cx - 48, head_cy - 12), (cx - 6, head_cy - 94)],
        [(cx - 14, head_cy - 100), (cx + 26, head_cy - 8), (cx + 68, head_cy - 94)],
        [(cx + 62, head_cy - 96), (cx + 114, head_cy - 2), (cx + 168, head_cy - 88)],
    ]
    for tri in bangs:
        d.polygon(tri, fill=HAIR_MAIN)
        d.line([tri[0], tri[1], tri[2]], fill=OUTLINE, width=6, joint="curve")

    # Cute side locks framing face
    d.polygon([(cx - 178, head_cy - 70), (cx - 208, head_cy + 148), (cx - 146, head_cy + 92)], fill=HAIR_MAIN, outline=OUTLINE, width=6)
    d.polygon([(cx + 178, head_cy - 70), (cx + 208, head_cy + 148), (cx + 146, head_cy + 92)], fill=HAIR_MAIN, outline=OUTLINE, width=6)

    # Signature ahoge sprout on top
    d.arc((cx - 8, head_cy - 252, cx + 78, head_cy - 156), start=110, end=320, fill=OUTLINE, width=16)
    d.arc((cx - 8, head_cy - 252, cx + 78, head_cy - 156), start=110, end=320, fill=HAIR_MAIN, width=8)

    # Two golden-coral star hairpins on viewer's right bang
    draw_star(d, cx + 104, head_cy - 82, 20, 9, STAR_GOLD, outline=OUTLINE, width=3)
    draw_star(d, cx + 132, head_cy - 54, 14, 6, CORAL, outline=OUTLINE, width=3)

    # Apply subtle head/body tilt before placing foreground arms for clean alignment
    if tilt_deg != 0.0:
        layer = layer.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, center=(cx, H * 0.72))
        d = ImageDraw.Draw(layer)

    # ---- Arms / Hands per pose ----
    l_sh = (cx - 165, body_top + 66)
    r_sh = (cx + 165, body_top + 66)

    if pose_name == "wave_greet":
        draw_sleeve_arm(d, l_sh, (cx - 190, body_top + 250))
        draw_sleeve_arm(d, r_sh, (cx + 270, head_cy + 58), draw_fingers=True)
    elif pose_name == "thinking":
        draw_sleeve_arm(d, l_sh, (cx - 188, body_top + 250))
        draw_sleeve_arm(d, r_sh, (cx + 68, head_cy + 148), pointing=False)
        # Small floating question badge (no green)
        d.ellipse((cx + 195, head_cy - 185, cx + 258, head_cy - 122), fill=SKY_BLUE, outline=OUTLINE, width=5)
        d.text((cx + 216, head_cy - 170), "?", fill=SHIRT_WHITE)
    elif pose_name == "happy_cheer":
        draw_sleeve_arm(d, l_sh, (cx - 210, head_cy + 148))
        draw_sleeve_arm(d, r_sh, (cx + 210, head_cy + 148))
        draw_star(d, cx - 262, head_cy - 70, 24, 10, STAR_GOLD, outline=OUTLINE, width=3)
        draw_star(d, cx + 266, head_cy - 40, 20, 9, CORAL, outline=OUTLINE, width=3)
    elif pose_name == "action_launch":
        draw_sleeve_arm(d, l_sh, (cx - 188, body_top + 250))
        draw_sleeve_arm(d, r_sh, (cx + 245, head_cy + 115), pointing=True)
        # Golden & sky-blue sparkles near fingertip
        draw_star(d, cx + 286, head_cy + 16, 24, 10, STAR_GOLD, outline=OUTLINE, width=3)
        draw_star(d, cx + 246, head_cy + 8, 16, 7, SKY_BLUE, outline=OUTLINE, width=3)
    elif pose_name == "surprised":
        draw_sleeve_arm(d, l_sh, (cx - 196, head_cy + 115))
        draw_sleeve_arm(d, r_sh, (cx + 196, head_cy + 115))
        # Cute exclamation lines (coral/gold)
        d.line((cx - 220, head_cy - 150, cx - 252, head_cy - 190), fill=CORAL, width=10)
        d.line((cx + 220, head_cy - 150, cx + 252, head_cy - 190), fill=STAR_GOLD, width=10)
    elif pose_name == "listening":
        draw_sleeve_arm(d, l_sh, (cx - 185, body_top + 250))
        draw_sleeve_arm(d, r_sh, (cx + 188, head_cy + 50))
        # Subtle sound wave arcs in sky-blue
        d.arc((cx + 235, head_cy - 20, cx + 285, head_cy + 70), start=-60, end=60, fill=SKY_BLUE, width=8)
        d.arc((cx + 255, head_cy - 40, cx + 315, head_cy + 90), start=-60, end=60, fill=CORAL, width=8)
    else:
        draw_sleeve_arm(d, l_sh, (cx - 185, body_top + 250))
        draw_sleeve_arm(d, r_sh, (cx + 185, body_top + 250))

    # Composite onto flat chroma-key green background so scripts/process_sprites.py runs end-to-end
    bg = Image.new("RGBA", (W, H), (*CHROMA_GREEN, 255))
    bg.alpha_composite(layer)
    return bg.convert("RGB").resize((768, 768), Image.Resampling.LANCZOS)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    poses = [
        "idle_closed",
        "idle_blink",
        "talk_half",
        "talk_open",
        "wave_greet",
        "thinking",
        "happy_cheer",
        "action_launch",
        "surprised",
        "listening",
    ]
    for p in poses:
        img = render_pose(p)
        out = RAW_DIR / f"{p}.png"
        img.save(out, "PNG")
        print(f"[starter] saved {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
