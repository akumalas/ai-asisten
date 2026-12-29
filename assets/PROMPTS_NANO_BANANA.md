# Prompt Nano Banana — Paket 10 Sprite VTuber (Gaya Akeno Himejima, SFW)

Gunakan prompt ini di **Nano Banana** (Gemini Image / Google AI Studio / atau otomatis lewat `scripts/generate_sprites_gemini.py`) untuk menghasilkan karakter VTuber elegan bergaya **Akeno Himejima** (rambut hitam panjang berikat pita oranye-merah, mata ungu amethyst, blazer akademi hitam, pita merah di kerah) yang konsisten dan siap dipotong otomatis tanpa background (*chroma-key*).

> **PENTING:** Simpan setiap file PNG hasil generate ke folder `assets/raw/<nama_pose>.png`, lalu jalankan:
> ```powershell
> backend\.venv\Scripts\python.exe scripts\process_sprites.py
> ```

---

## 1. Master Anchor — `assets/raw/idle_closed.png`
Generate gambar ini **pertama kali**, lalu jadikan sebagai **reference image** untuk 9 pose berikutnya.

```text
High-quality, tasteful, completely SFW anime VTuber character sprite for chroma-key extraction (inspired by Akeno Himejima's iconic elegant aesthetic).
Waist-up front-facing framing, centered horizontally with generous empty padding on all four sides (no cropped hair, head, shoulders, or hands).
Very long flowing jet-black hair cascading gracefully past her shoulders, loosely tied low at the back with an orange-gold and crimson hair ribbon, long straight side-locks framing her cheeks, soft parted bangs.
Large luminous violet-amethyst anime eyes with crisp highlights, soft fair skin with subtle rosy anime blush.
Outfit (modest & SFW): sleek black/dark-navy Japanese academy blazer worn over a crisp white collared blouse with a crimson bow ribbon tied neatly at the collar, dark pleated skirt.
STRICT COLOR RULE: ABSOLUTELY ZERO green, teal, mint, lime, olive, or emerald colors anywhere on her hair, eyes, skin, ribbon, outfit, or linework!
POSE: Graceful relaxed standing neutral front-facing pose, arms down naturally at her sides, both violet-amethyst eyes open looking warmly at the viewer, gentle closed-mouth smile.
ART STYLE: High-quality modern Japanese Live2D VTuber character illustration, crisp clean anime linework, vibrant smooth cel-shading and glossy hair highlights.
BACKGROUND (CRITICAL): Completely flat, solid, uniform pure chroma-key green (#00FF00) background, zero shadows, zero gradients, zero vignette, zero text, zero props, zero borders.
```

---

## 2. Varian Wajah & Lip-Sync (Lampirkan `idle_closed.png` sebagai referensi)

- **`idle_blink.png`**: Keep exact body/hair/outfit/framing/`#00FF00` bg; change ONLY eyes to softly closed in a warm serene happy blink, mouth closed smiling.
- **`talk_half.png`**: Keep exact body/hair/outfit/framing/`#00FF00` bg; change ONLY mouth to half-open mid-speech in a cute natural anime talking shape.
- **`talk_open.png`**: Keep exact body/hair/outfit/framing/`#00FF00` bg; change ONLY mouth to open wider in an expressive cheerful speaking shape.

---

## 3. Pose & Gerakan Ekspresif (Lampirkan `idle_closed.png` sebagai referensi)

- **`wave_greet.png`**: Raising her right hand gracefully to wave warmly at the viewer with a bright welcoming smile.
- **`thinking.png`**: Slight playful head tilt, right index finger gently resting against cheek/chin, violet eyes glancing upward thoughtfully with a gentle playful smile.
- **`happy_cheer.png`**: Radiant joyful smile with happy curved closed eyes (`^ ^`), both hands raised gently near chest/cheeks in a warm cheerful pose.
- **`action_launch.png`**: Confident graceful smile, pointing one hand slightly forward/upward as if casting a command, tiny golden and violet sparkles near fingertip (NO green!).
- **`surprised.png`**: Cute surprised amazed expression, wide sparkling violet eyes, small round `o` mouth, hands raised gently near cheeks.
- **`listening.png`**: Leaning slightly forward with a warm attentive smile, one hand cupped gracefully near her ear as if listening closely to the user.

---

## Generate Otomatis dengan Gemini API Key
```powershell
backend\.venv\Scripts\python.exe scripts\generate_sprites_gemini.py --model gemini-nano-banana-3
```
