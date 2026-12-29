"""Python acoustic voice style learner for Akeno VTuber Assistant.

Extracts non-biometric acoustic style features (pitch F0 distribution, voiced cadence,
pause duration, spectral warmth, and breathiness/air ratio) from a reference YouTube
URL or local audio file, calibrates deltas against baseline Edge-TTS (id-ID-GadisNeural),
and saves backend/voice_profile.json.

Usage:
    backend\.venv\Scripts\python.exe scripts\learn_voice_style.py --url "https://youtu.be/..."
    backend\.venv\Scripts\python.exe scripts\learn_voice_style.py --file "path\to\sample.wav"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
REF_DIR = ROOT / "assets" / "voice_ref"
PROFILE_PATH = ROOT / "backend" / "voice_profile.json"
TARGET_SR = 24000
MAX_SECONDS = 75


def default_velvety_profile(note: str = "Profil akustik bawaan (lembut, hangat, sedikit pelan & elegan).") -> Dict[str, Any]:
    return {
        "source": "builtin:akeno_sultry",
        "source_type": "preset",
        "learned_at": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "reference_metrics": {
            "f0_median_hz": 208.0,
            "f0_p25_hz": 182.0,
            "f0_p75_hz": 236.0,
            "f0_range_hz": 54.0,
            "voiced_ratio": 0.62,
            "avg_pause_ms": 420.0,
            "spectral_centroid_hz": 1780.0,
            "warmth_ratio": 0.36,
            "air_ratio": 0.085,
        },
        "baseline_metrics": {},
        "tts_calibration": {
            "pitch_delta_hz": -8,
            "rate_delta_pct": -10,
            "warmth_gain_db": 3.4,
            "presence_cut_db": -2.4,
            "air_gain_db": 2.6,
            "comp_ratio": 2.6,
            "reverb_decay": 0.075,
        },
    }


def _get_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _convert_to_wav_mono(input_path: Path, output_path: Path, max_seconds: int = MAX_SECONDS) -> None:
    cmd = [
        _get_ffmpeg_exe(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-t",
        str(max_seconds),
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "-sample_fmt",
        "s16",
        str(output_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"FFmpeg konversi gagal: {proc.stderr[:300]}")


def _load_wav_float(wav_path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def extract_acoustic_metrics(wav_path: Path) -> Dict[str, float]:
    """Extract F0 pitch statistics, pause/cadence rhythm, and spectral warmth/air ratios."""
    audio, sr = _load_wav_float(wav_path)
    if len(audio) < sr // 2:
        raise ValueError("Durasi audio terlalu pendek (< 0.5 detik).")

    # Normalize peak softly
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio / peak * 0.9

    # Bandpass filter for clean speech analysis (80Hz - 7500Hz)
    nyq = sr * 0.5
    b, a = butter(4, [80.0 / nyq, min(7500.0, nyq - 100.0) / nyq], btype="band")
    sig = filtfilt(b, a, audio).astype(np.float32)

    # Frame-based RMS VAD
    frame_len = int(sr * 0.04)  # 40ms
    hop_len = int(sr * 0.015)   # 15ms
    rms_list = []
    frames = []
    for start in range(0, len(sig) - frame_len, hop_len):
        fr = sig[start : start + frame_len]
        rms_list.append(float(np.sqrt(np.mean(fr * fr) + 1e-12)))
        frames.append(fr)

    rms = np.array(rms_list, dtype=np.float32)
    # Adaptive speech threshold: ignore bottom silence floor
    noise_floor = float(np.percentile(rms, 15))
    speech_thresh = max(noise_floor * 2.4, float(np.percentile(rms, 55)) * 0.32, 0.015)
    is_voiced_energy = rms >= speech_thresh

    # Pause & cadence stats
    voiced_ratio = float(np.mean(is_voiced_energy))
    pause_lengths = []
    cur_pause = 0
    for v in is_voiced_energy:
        if not v:
            cur_pause += 1
        elif cur_pause > 0:
            pause_ms = cur_pause * (hop_len / sr) * 1000.0
            if 120.0 <= pause_ms <= 2200.0:
                pause_lengths.append(pause_ms)
            cur_pause = 0
    avg_pause_ms = float(np.median(pause_lengths)) if pause_lengths else 360.0

    # F0 Pitch tracking via normalized autocorrelation on energetic frames (75Hz - 450Hz)
    min_lag = int(sr / 450.0)
    max_lag = int(sr / 75.0)
    window = np.hanning(frame_len).astype(np.float32)
    f0_vals = []
    spec_centroids = []
    warmth_ratios = []
    air_ratios = []
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)

    warm_mask = (freqs >= 170.0) & (freqs <= 460.0)
    mid_mask = (freqs >= 170.0) & (freqs <= 7500.0)
    air_mask = (freqs >= 5000.0) & (freqs <= 8500.0)

    for fr, active in zip(frames, is_voiced_energy):
        if not active:
            continue
        wfr = fr * window
        # Spectrum stats
        mag = np.abs(np.fft.rfft(wfr))
        power = mag * mag
        total_p = float(np.sum(power[mid_mask]) + 1e-12)
        spec_centroids.append(float(np.sum(freqs * mag) / (np.sum(mag) + 1e-12)))
        warmth_ratios.append(float(np.sum(power[warm_mask]) / total_p))
        air_ratios.append(float(np.sum(power[air_mask]) / total_p))

        # Autocorrelation F0
        acf = np.correlate(wfr, wfr, mode="full")[frame_len - 1 :]
        if acf[0] <= 1e-9:
            continue
        seg = acf[min_lag:max_lag]
        if len(seg) == 0:
            continue
        peak_idx = int(np.argmax(seg))
        corr_strength = float(seg[peak_idx] / acf[0])
        if corr_strength >= 0.42:
            f0 = float(sr / (min_lag + peak_idx))
            f0_vals.append(f0)

    if len(f0_vals) < 8:
        raise ValueError("Tidak cukup segmen suara jernih terdeteksi di audio referensi.")

    f0_arr = np.array(f0_vals, dtype=np.float32)
    f0_p25 = float(np.percentile(f0_arr, 25))
    f0_med = float(np.median(f0_arr))
    f0_p75 = float(np.percentile(f0_arr, 75))

    return {
        "duration_sec": round(len(audio) / float(sr), 1),
        "f0_frames": len(f0_vals),
        "f0_median_hz": round(f0_med, 1),
        "f0_p25_hz": round(f0_p25, 1),
        "f0_p75_hz": round(f0_p75, 1),
        "f0_range_hz": round(f0_p75 - f0_p25, 1),
        "voiced_ratio": round(voiced_ratio, 3),
        "avg_pause_ms": round(avg_pause_ms, 1),
        "spectral_centroid_hz": round(float(np.median(spec_centroids)), 1),
        "warmth_ratio": round(float(np.median(warmth_ratios)), 4),
        "air_ratio": round(float(np.median(air_ratios)), 4),
    }


async def measure_edge_tts_baseline(voice: str = "id-ID-GadisNeural") -> Dict[str, float]:
    """Synthesize a clean Indonesian calibration phrase with raw Edge-TTS and measure its baseline acoustics."""
    import edge_tts

    REF_DIR.mkdir(parents=True, exist_ok=True)
    mp3_path = REF_DIR / "_baseline.mp3"
    wav_path = REF_DIR / "_baseline_24k.wav"
    sample_text = (
        "Halo, selamat datang kembali. Hari ini aku akan menemanimu dengan tenang, "
        "hangat, dan penuh perhatian. Ada sesuatu yang ingin kamu ceritakan?"
    )
    comm = edge_tts.Communicate(text=sample_text, voice=voice, rate="+0%", pitch="+0Hz")
    await comm.save(str(mp3_path))
    _convert_to_wav_mono(mp3_path, wav_path, max_seconds=20)
    return extract_acoustic_metrics(wav_path)


def compute_tts_calibration(ref: Dict[str, float], base: Dict[str, float]) -> Dict[str, Any]:
    """Map acoustic feature differences to safe, natural, velvety neural-TTS + DSP parameters."""
    # Gentle pitch offset matching warmth of reference voice (clamped so voice never distorts)
    f0_diff = ref["f0_median_hz"] - base.get("f0_median_hz", 230.0)
    # Use soft proportional shift (~35%) + slight sultry downward bias if reference is warm/calm
    pitch_delta = int(round(np.clip(f0_diff * 0.35 - 3.0, -12.0, 2.0)))

    # Slower, unhurried cadence when reference has longer pauses or lower voiced density
    pause_factor = (ref["avg_pause_ms"] - 320.0) / 140.0
    rate_delta = int(round(np.clip(-6.0 - pause_factor * 3.0, -15.0, 0.0)))

    # Warm chest EQ boost based on low-mid warmth ratio
    warm_delta = (ref["warmth_ratio"] - base.get("warmth_ratio", 0.25)) * 12.0
    warmth_gain = round(float(np.clip(2.6 + warm_delta, 1.8, 4.8)), 2)

    # Velvety air shelf based on high-frequency breathiness ratio
    air_delta = (ref["air_ratio"] - base.get("air_ratio", 0.04)) * 28.0
    air_gain = round(float(np.clip(2.0 + air_delta, 1.2, 3.8)), 2)

    # Presence de-harshing slightly stronger when reference centroid is warmer/darker
    centroid_diff = ref["spectral_centroid_hz"] - base.get("spectral_centroid_hz", 2100.0)
    presence_cut = round(float(np.clip(-2.2 + (centroid_diff / 1800.0), -3.5, -1.2)), 2)

    return {
        "pitch_delta_hz": pitch_delta,
        "rate_delta_pct": rate_delta,
        "warmth_gain_db": warmth_gain,
        "presence_cut_db": presence_cut,
        "air_gain_db": air_gain,
        "comp_ratio": 2.6,
        "reverb_decay": 0.075,
    }


def download_youtube_audio(url: str) -> Path:
    """Download audio track from YouTube using standard yt-dlp (no anti-bot bypass)."""
    REF_DIR.mkdir(parents=True, exist_ok=True)
    for old in REF_DIR.glob("reference_raw.*"):
        try:
            old.unlink()
        except Exception:
            pass
    out_tpl = str(REF_DIR / "reference_raw.%(ext)s")
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "-x",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "-o",
        out_tpl,
        url,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"yt-dlp gagal mengunduh audio: {err[:400]}")
    wav_files = sorted(REF_DIR.glob("reference_raw.*"))
    if not wav_files:
        raise RuntimeError("File audio hasil unduhan tidak ditemukan.")
    return wav_files[0]


def learn_from_source(source: str, is_url: bool = False) -> Dict[str, Any]:
    REF_DIR.mkdir(parents=True, exist_ok=True)
    if is_url or source.lower().startswith(("http://", "https://")):
        src_path = download_youtube_audio(source)
        source_type = "youtube"
    else:
        src_path = Path(source).expanduser()
        if not src_path.exists():
            raise FileNotFoundError(f"File audio tidak ditemukan: {src_path}")
        source_type = "local_file"

    wav_24k = REF_DIR / "reference_24k.wav"
    _convert_to_wav_mono(src_path, wav_24k, max_seconds=MAX_SECONDS)
    ref_metrics = extract_acoustic_metrics(wav_24k)

    base_metrics: Dict[str, float] = {}
    try:
        base_metrics = asyncio.run(measure_edge_tts_baseline())
    except Exception:
        pass

    calibration = compute_tts_calibration(ref_metrics, base_metrics)
    profile = {
        "source": source,
        "source_type": source_type,
        "learned_at": datetime.now().isoformat(timespec="seconds"),
        "note": f"Dipelajari dari {source_type} ({ref_metrics['duration_sec']}s, {ref_metrics['f0_frames']} frame bersuara).",
        "reference_metrics": ref_metrics,
        "baseline_metrics": base_metrics,
        "tts_calibration": calibration,
    }
    PROFILE_PATH.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
    return profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a reference voice clip to calibrate Akeno's vocal style.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--url", help="YouTube or media URL")
    group.add_argument("--file", help="Local WAV/MP3/M4A file path")
    group.add_argument("--init-default", action="store_true", help="Write built-in velvety Akeno profile")
    args = parser.parse_args()

    try:
        if args.init_default:
            prof = default_velvety_profile()
            PROFILE_PATH.write_text(json.dumps(prof, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(prof, indent=2, ensure_ascii=False))
            return 0
        src = args.url if args.url else args.file
        prof = learn_from_source(src, is_url=bool(args.url))
        print(json.dumps(prof, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
