"""Screen-Awareness (screenshot capture & saving) engine for Akeno VTuber Assistant."""
from __future__ import annotations

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Tuple

from PIL import Image, ImageGrab


def capture_screen_jpeg(max_width: int = 1280, quality: int = 82) -> Tuple[bytes, Tuple[int, int]]:
    """Capture the primary desktop screen as a compressed RGB JPEG in memory."""
    img = ImageGrab.grab(all_screens=False)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width > max_width:
        ratio = max_width / float(img.width)
        new_size = (max_width, max(1, int(round(img.height * ratio))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), (img.width, img.height)


def save_screenshot_file() -> Dict[str, Any]:
    """Capture a full-resolution PNG screenshot into Pictures/Akeno_Screenshots."""
    try:
        out_dir = Path.home() / "Pictures" / "Akeno_Screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"akeno_shot_{stamp}.png"
        img = ImageGrab.grab(all_screens=False)
        img.save(out_path, "PNG")
        return {
            "ok": True,
            "path": str(out_path),
            "size": [img.width, img.height],
            "message": f"Screenshot disimpan: {out_path.name}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Gagal mengambil screenshot: {exc}",
        }
