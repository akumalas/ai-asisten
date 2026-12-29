"""Generate consistent Hana VTuber sprites using Gemini / Nano Banana image generation API.

Usage:
    backend\.venv\Scripts\python.exe scripts\generate_sprites_gemini.py
    backend\.venv\Scripts\python.exe scripts\generate_sprites_gemini.py --model gemini-nano-banana-3
    backend\.venv\Scripts\python.exe scripts\generate_sprites_gemini.py --only wave_greet

Reads GEMINI_API_KEY from environment or from backend/config.json ("gemini_api_key").
Automatically runs scripts/process_sprites.py after generation to chroma-key and update assets/sprites/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Dict, List

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "backend" / "config.json"
RAW_DIR = ROOT / "assets" / "raw"
PROCESS_SCRIPT = ROOT / "scripts" / "process_sprites.py"

CHARACTER_SPEC = (
    "Elegant, charming, completely SFW anime VTuber girl inspired by Akeno Himejima's iconic aesthetic, "
    "waist-up front-facing framing centered horizontally with generous empty padding on all four sides (no cropped hair, "
    "head, shoulders, or hands). Very long flowing jet-black hair cascading gracefully past her shoulders, loosely tied low "
    "at the back with an orange-gold and crimson hair ribbon, long straight side-locks framing her cheeks, soft parted bangs. "
    "Large luminous violet-amethyst anime eyes with crisp highlights, soft fair skin with subtle rosy anime blush. "
    "Outfit (tasteful, modest & SFW): sleek black/dark-navy Japanese academy blazer worn over a crisp white collared blouse "
    "with a crimson bow ribbon tied neatly at the collar, dark pleated skirt. "
    "STRICT COLOR RULE: ABSOLUTELY ZERO green, teal, mint, lime, olive, or emerald colors anywhere on her hair, eyes, skin, "
    "ribbon, outfit, or linework! "
    "Art style: high-quality modern Japanese Live2D VTuber character illustration, crisp clean anime linework, "
    "vibrant smooth cel-shading and glossy hair highlights. "
    "BACKGROUND (CRITICAL): completely flat solid uniform pure chroma-key green (#00FF00) background, zero shadows, "
    "zero gradients, zero vignette, zero text, zero props, zero borders."
)

ANCHOR_PROMPT = (
    f"{CHARACTER_SPEC}\n\n"
    "POSE (idle_closed): Graceful relaxed standing neutral front-facing pose, arms down naturally at her sides. "
    "Both violet-amethyst eyes fully open looking warmly at the viewer. Gentle charming closed-mouth smile."
)

VARIANT_PROMPTS: Dict[str, str] = {
    "idle_blink": (
        "Using the EXACT same character, body pose, jet-black hair, orange-gold ribbon, blazer, crimson bow, framing, "
        "head angle, linework, and flat solid pure green (#00FF00) background from the reference image, change ONLY the eyes: "
        "eyes softly closed in a warm serene happy blink, mouth gently closed smiling. Keep every other pixel and proportion identical."
    ),
    "talk_half": (
        "Using the EXACT same character, body pose, jet-black hair, orange-gold ribbon, blazer, crimson bow, violet eyes, framing, "
        "head angle, linework, and flat solid pure green (#00FF00) background from the reference image, change ONLY the mouth: "
        "violet eyes open looking warmly at viewer, mouth half-open mid-speech in a cute natural anime talking shape. Keep every other detail identical."
    ),
    "talk_open": (
        "Using the EXACT same character, body pose, jet-black hair, orange-gold ribbon, blazer, crimson bow, violet eyes, framing, "
        "head angle, linework, and flat solid pure green (#00FF00) background from the reference image, change ONLY the mouth: "
        "violet eyes open looking warmly at viewer, mouth open wider in an expressive cheerful speaking shape. Keep every other detail identical."
    ),
    "wave_greet": (
        "Preserve the EXACT same anime VTuber character (jet-black flowing hair, orange-gold and crimson low ribbon, violet eyes, "
        "black academy blazer, white collared blouse, crimson bow ribbon, pleated dark skirt, art style, waist-up framing, and "
        "flat solid pure chroma-key green #00FF00 background) from the reference image. "
        "Change pose and expression: raising her right hand gracefully to wave warmly at the viewer with a bright welcoming smile. ZERO green on character."
    ),
    "thinking": (
        "Preserve the EXACT same anime VTuber character from the reference image (identical hair, orange-gold ribbon, outfit, "
        "art style, waist-up framing, flat solid pure green #00FF00 background). "
        "Change pose and expression: slight playful head tilt, right index finger gently resting against her cheek/chin, "
        "violet eyes glancing upward thoughtfully with a gentle playful smile. ZERO green on character."
    ),
    "happy_cheer": (
        "Preserve the EXACT same anime VTuber character from the reference image (identical hair, orange-gold ribbon, outfit, "
        "art style, waist-up framing, flat solid pure green #00FF00 background). "
        "Change pose and expression: radiant joyful smile with happy curved closed eyes (^ ^), both hands raised gently near her chest/cheeks "
        "in a warm cheerful pose. ZERO green on character."
    ),
    "action_launch": (
        "Preserve the EXACT same anime VTuber character from the reference image (identical hair, orange-gold ribbon, outfit, "
        "art style, waist-up framing, flat solid pure green #00FF00 background). "
        "Change pose and expression: confident graceful smile, pointing one hand slightly forward and upward as if casting a command, "
        "tiny golden and violet sparkles near her fingertip (NO green sparkles). ZERO green on character."
    ),
    "surprised": (
        "Preserve the EXACT same anime VTuber character from the reference image (identical hair, orange-gold ribbon, outfit, "
        "art style, waist-up framing, flat solid pure green #00FF00 background). "
        "Change pose and expression: cute surprised amazed expression, wide sparkling violet eyes, small round 'o' mouth, "
        "hands raised gently near her cheeks. ZERO green on character."
    ),
    "listening": (
        "Preserve the EXACT same anime VTuber character from the reference image (identical hair, orange-gold ribbon, outfit, "
        "art style, waist-up framing, flat solid pure green #00FF00 background). "
        "Change pose and expression: leaning slightly forward with a warm attentive smile, one hand cupped gracefully near her ear "
        "as if listening closely to the user. ZERO green on character."
    ),
}


def load_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            key = str(cfg.get("gemini_api_key", "")).strip()
            if key:
                return key
        except Exception:
            pass
    return ""


def save_generated_image(response, out_path: Path) -> bool:
    for cand in getattr(response, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                img = Image.open(BytesIO(inline.data))
                img.save(out_path, "PNG")
                return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Hana VTuber sprites with Gemini/Nano Banana API.")
    parser.add_argument(
        "--model",
        default="gemini-nano-banana-3",
        help="Gemini / Nano Banana image model name (e.g. gemini-nano-banana-3 or gemini-nano-banana-2.1)",
    )
    parser.add_argument("--only", help="Generate only a single pose name (e.g. wave_greet)")
    parser.add_argument("--skip-process", action="store_true", help="Do not run process_sprites.py afterwards")
    args = parser.parse_args()

    api_key = load_api_key()
    if not api_key:
        print(
            "ERROR: GEMINI_API_KEY tidak ditemukan. Set environment variable GEMINI_API_KEY "
            "atau isi Gemini API Key di Pengaturan Hana (backend/config.json).",
            file=sys.stderr,
        )
        return 1

    from google import genai
    from google.genai import types

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"])

    anchor_path = RAW_DIR / "idle_closed.png"
    targets: List[str]
    if args.only:
        if args.only != "idle_closed" and args.only not in VARIANT_PROMPTS:
            print(f"ERROR: Pose '{args.only}' tidak dikenal.", file=sys.stderr)
            return 1
        targets = [args.only]
    else:
        targets = ["idle_closed", *VARIANT_PROMPTS.keys()]

    # Step 1: Anchor image if needed
    if "idle_closed" in targets:
        print(f"[generate] idle_closed (model={args.model})...")
        resp = client.models.generate_content(model=args.model, contents=[ANCHOR_PROMPT], config=cfg)
        if not save_generated_image(resp, anchor_path):
            print("ERROR: Model tidak mengembalikan gambar untuk idle_closed.", file=sys.stderr)
            return 1
        print(f"  saved -> {anchor_path}")

    # Step 2: Reference-locked variants
    variant_targets = [t for t in targets if t != "idle_closed"]
    if variant_targets:
        if not anchor_path.exists():
            print("ERROR: assets/raw/idle_closed.png belum ada. Generate idle_closed dulu.", file=sys.stderr)
            return 1
        ref_img = Image.open(anchor_path).convert("RGB")
        for pose_name in variant_targets:
            print(f"[generate] {pose_name} (reference=idle_closed.png)...")
            resp = client.models.generate_content(
                model=args.model,
                contents=[VARIANT_PROMPTS[pose_name], ref_img],
                config=cfg,
            )
            out_path = RAW_DIR / f"{pose_name}.png"
            if not save_generated_image(resp, out_path):
                print(f"  WARNING: Gagal mendapat gambar untuk {pose_name}")
            else:
                print(f"  saved -> {out_path}")

    if not args.skip_process:
        print("Menjalankan pipeline chroma-key scripts/process_sprites.py...")
        subprocess.run([sys.executable, str(PROCESS_SCRIPT)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
