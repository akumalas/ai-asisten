# Akeno — Asisten AI VTuber Desktop

Asisten AI pribadi bergaya **VTuber anime (Akeno Himejima aesthetic, SFW)** yang melayang transparan di desktop Windows kamu. Setiap pose dan gerakan Akeno dibuat dengan **Nano Banana**, suaranya memakai **Edge-TTS Bahasa Indonesia natural**, dilengkapi **Memori Jangka Panjang**, **Screen-Awareness (Vision)**, dan **Wake Word Hands-Free ("Hey Akeno")**.

## Cara Menjalankan
1. Klik dua kali `start-akeno.bat` di dalam folder proyek.
2. Backend FastAPI otomatis menyala di `http://127.0.0.1:8765`, lalu Akeno muncul melayang di pojok kanan bawah layar.
3. Area kosong di sekitar Akeno tembus klik (*click-through*), sehingga tidak mengganggu aplikasi lain.

## Fitur Utama
- **Multi-Provider AI**: Gemini API (utama, audio & vision multimodal), Ollama lokal, atau OpenAI-compatible.
- **Memori Jangka Panjang**: coba ketik/ucapkan `"namaku ..."`, `"ingat bahwa ..."`, `"apa yang kamu ingat?"`, `"lupakan ..."`, atau kelola di **Pengaturan → Memori**.
- **Screen-Awareness (👁)**: klik ikon **Mata (👁)** di dock atau bilang `"lihat layarku"` / `"baca error di layar"` (butuh Gemini API key atau model vision Ollama/OpenAI). Untuk menyimpan screenshot: `"ambil screenshot"` → tersimpan di `Pictures/Akeno_Screenshots`.
- **Mode Siaga Hands-Free (Wake Word)**: klik ikon **Gelombang Suara** di dock (atau aktifkan di **Pengaturan → Suara**). Panggil *"Hey Akeno"* lalu ucapkan perintahmu, atau langsung *"Hey Akeno buka kalkulator"*. Otomatis jeda saat Akeno sedang bicara agar tidak memicu *echo*.
- **Kontrol Aplikasi Windows**: `"buka chrome"`, `"buka kalkulator"`, `"buka youtube"`, `"buka downloads"`, `"volume naik"`, `"jam berapa"`.

## Menambah Pose Nano Banana Baru
Simpan gambar baru dengan latar hijau solid `#00FF00` (tanpa warna hijau pada karakter) ke `assets/raw/<nama_pose>.png`, lalu jalankan:
```powershell
backend\.venv\Scripts\python.exe scripts\process_sprites.py
```
Lihat [assets/PROMPTS_NANO_BANANA.md](assets/PROMPTS_NANO_BANANA.md) untuk daftar prompt referensi lengkap.
