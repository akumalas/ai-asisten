# Roadmap — Akeno VTuber AI Assistant

Proyek jangka panjang membangun asisten AI VTuber anime pribadi (**Akeno**) yang berjalan melayang secara transparan di desktop Windows, bisa diajak mengobrol dengan suara Bahasa Indonesia natural, mengingat informasi penting lintas sesi, melihat layar saat diminta, dipanggil secara *hands-free*, mengeksekusi perintah aplikasi laptop, dan setiap gerakannya dihasilkan dengan **Nano Banana**.

## Fase 1 — Pondasi Utama (Selesai)
- [x] Paket 10 sprite Nano Banana konsisten bergaya Akeno Himejima (SFW): `idle_closed`, `idle_blink`, `talk_half`, `talk_open`, `wave_greet`, `thinking`, `happy_cheer`, `action_launch`, `surprised`, `listening`.
- [x] Pipeline chroma-key + despill otomatis (`scripts/process_sprites.py`) ke PNG transparan `768×768` sejajar (±1 px) + ikon tray.
- [x] Backend FastAPI Python 3.11 (Multi-provider Gemini / Ollama / OpenAI, Edge-TTS, STT, 246+ Windows app discovery & launcher).
- [x] Overlay desktop transparan Electron (always-on-top, click-through area transparan, drag posisi, system tray, lip-sync RMS audio real-time, blinking, Pose Studio, Pengaturan).

## Fase 2 — Identitas Akeno, Memori, Vision & Wake Word (Selesai)
- [x] Rebrand penuh menjadi **Akeno** (elegan, lembut, hangat & sedikit playful ala *"Ara ara~"*, palet UI ungu-amethyst & emas).
- [x] **Memori Jangka Panjang (`long_term_memory.py`)**: mengingat nama, preferensi, hobi, aplikasi favorit, dan catatan penting lintas sesi + tab **Memori** di Pengaturan.
- [x] **Screen-Awareness (`vision_engine.py`)**: tombol **Lihat Layar (👁)**, deteksi otomatis perintah *"lihat layar"* / *"baca error di layar"*, serta tool/perintah `"ambil screenshot"` ke `Pictures/Akeno_Screenshots`.
- [x] **Wake Word Hands-Free (`wakeword.js` + `/api/wake-check`)**: mode siaga mikrofon ringan dengan VAD otomatis & anti-echo pause saat Akeno bicara — cukup panggil *"Hey Akeno"* (atau langsung *"Hey Akeno buka kalkulator"*).
- [x] Single-instance lock di Electron untuk mencegah jendela duplikat & bentrok cache.

## Fase 3 — Otomasi & Kecerdasan Proaktif
- [ ] **Pengingat proaktif & jadwal harian** (timer/alarm bersuara dari Akeno).
- [ ] **Studio Pose & Outfit Nano Banana tambahan** (ekspresi malu, mengantuk, memegang cangkir teh, kostum kasual/kimono).
- [ ] **Otomasi browser & workflow** (buka tab belajar/kerja sekaligus, mode fokus, ringkasan berita/cuaca).
- [ ] **Opsi 100% offline**: integrasi lokal **Whisper** untuk STT dan **VOICEVOX / Kokoro / Piper** untuk TTS.
