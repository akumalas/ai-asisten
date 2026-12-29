"""Voice engine: Edge-TTS neural synthesis, acoustic voice profile calibration,
expressive Indonesian prosody shaping, FFmpeg velvety vocal mastering DSP, and STT."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import edge_tts
import httpx

BACKEND_DIR = Path(__file__).resolve().parent
VOICE_PROFILE_PATH = BACKEND_DIR / "voice_profile.json"

AKENO_PHONETIC_VARIANTS = ("akeno", "akino", "akenu", "akena", "aquino", "akno", "keno")
GREETING_PREFIXES = ("hey", "hai", "hei", "halo", "hello", "ok", "oke", "okay", "permisi")

DEFAULT_SULTRY_CALIBRATION: Dict[str, Any] = {
    "pitch_delta_hz": -8,
    "rate_delta_pct": -10,
    "warmth_gain_db": 3.4,
    "presence_cut_db": -2.4,
    "air_gain_db": 2.6,
    "comp_ratio": 2.6,
    "reverb_decay": 0.075,
}

EMOTION_MODULATION: Dict[str, Tuple[int, int]] = {
    # (rate_offset_pct, pitch_offset_hz)
    "neutral": (0, 0),
    "wave": (-3, -1),
    "happy": (-1, +1),
    "thinking": (-4, -2),
    "listening": (-3, -1),
    "action": (+2, 0),
    "surprised": (+3, +2),
    "sultry": (-5, -2),
    "wink": (-2, +1),
    "shy": (-3, +1),
}

_EN_STOPWORDS = {
    "the", "is", "are", "you", "your", "with", "for", "what", "would", "like",
    "today", "hello", "please", "here", "can", "will", "have", "this", "that",
    "doing", "good", "morning", "afternoon", "evening", "am", "im", "i'm",
    "my", "me", "to", "of", "in", "it", "how", "want", "need", "sure", "let",
}
_ID_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "aku", "kamu", "tidak",
    "bisa", "sudah", "untuk", "dengan", "apa", "hari", "mau", "ada", "ya",
    "nih", "kok", "sih", "dong", "selamat", "kita", "saja", "juga", "lagi",
    "sudah", "sedang", "kalau", "akan", "apa", "yuk", "gimana",
}


def detect_text_language(text: str) -> str:
    """Detect speech language: 'ja', 'en', or 'id'."""
    t = (text or "").strip()
    if not t:
        return "id"
    if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", t):
        return "ja"
    words = re.findall(r"[a-zA-Z']+", t.lower())
    if not words:
        return "id"
    en_hits = sum(1 for w in words if w in _EN_STOPWORDS)
    id_hits = sum(1 for w in words if w in _ID_STOPWORDS)
    if en_hits >= 2 and en_hits > id_hits:
        return "en"
    return "id"


def resolve_voice_for_language(base_voice: str, lang: str) -> str:
    """Pick the most natural Edge-TTS voice matching the target spoken language."""
    bv = (base_voice or "").strip()
    lc = (lang or "id").strip().lower()[:2]
    if lc == "ja":
        return bv if bv.startswith("ja-") else "ja-JP-NanamiNeural"
    if lc == "en":
        return bv if bv.startswith("en-") else "en-US-AvaMultilingualNeural"
    # Indonesian: keep user's choice if ID or Multilingual HD; otherwise default to EmmaMultilingualNeural
    if bv.startswith("id-") or "Multilingual" in bv:
        return bv
    return "en-US-EmmaMultilingualNeural"


def load_voice_profile() -> Dict[str, Any]:
    if VOICE_PROFILE_PATH.exists():
        try:
            data = json.loads(VOICE_PROFILE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("tts_calibration"), dict):
                return data
        except Exception:
            pass
    return {
        "source": "builtin:akeno_sultry",
        "source_type": "preset",
        "learned_at": "",
        "note": "Profil akustik bawaan (lembut, hangat, sedikit pelan & elegan).",
        "reference_metrics": {},
        "baseline_metrics": {},
        "tts_calibration": dict(DEFAULT_SULTRY_CALIBRATION),
    }


def _parse_signed_int(val: str, suffix: str) -> int:
    s = (val or "").strip().lower().replace(suffix.lower(), "").strip()
    try:
        return int(round(float(s)))
    except Exception:
        return 0


def resolve_voice_params(
    base_rate: str,
    base_pitch: str,
    emotion: str = "neutral",
    style_enabled: bool = True,
    style_preset: str = "akeno_learned",
) -> Tuple[str, str, Dict[str, Any]]:
    """Combine user config, learned voice profile delta, and subtle emotion modulation."""
    rate_val = _parse_signed_int(base_rate, "%")
    pitch_val = _parse_signed_int(base_pitch, "hz")
    preset = (style_preset or "akeno_learned").strip().lower()

    if not style_enabled or preset == "natural":
        return (f"{rate_val:+d}%", f"{pitch_val:+d}Hz", {})

    if preset == "akeno_sultry":
        cal = dict(DEFAULT_SULTRY_CALIBRATION)
    else:
        cal = dict(load_voice_profile().get("tts_calibration") or DEFAULT_SULTRY_CALIBRATION)

    er, ep = EMOTION_MODULATION.get((emotion or "neutral").lower(), (0, 0))
    total_rate = max(-28, min(15, rate_val + int(cal.get("rate_delta_pct", -8)) + er))
    total_pitch = max(-18, min(10, pitch_val + int(cal.get("pitch_delta_hz", -6)) + ep))
    return (f"{total_rate:+d}%", f"{total_pitch:+d}Hz", cal)


def clean_text_for_tts(text: str, expressive_pauses: bool = False) -> str:
    """Remove emotion tags, markdown formatting, URLs, and emojis before TTS."""
    t = re.sub(r"\[emotion:[^\]]+\]", "", text, flags=re.IGNORECASE)
    t = re.sub(r"```[\s\S]*?```", "", t)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"https?://\S+", "tautan", t)
    t = re.sub(r"[#>_]+", " ", t)
    t = re.sub(
        r"[\U0001F300-\U0001FAFF\U00002700-\U000027BF\u2600-\u26FF\uFE0F]+",
        "",
        t,
    )
    if expressive_pauses:
        # Turn anime soft-linger tildes and ellipses into graceful natural melodic glides/pauses
        t = re.sub(r"\b(ara\s*ara)\s*[~,\.…]*", r"\1, ", t, flags=re.IGNORECASE)
        t = re.sub(r"\b(fufu|huhu|hmm|hm|ah|eh)\s*[~]+", r"\1, ", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*~+\s*", ", ", t)
        t = re.sub(r"\.{4,}", "...", t)
        t = re.sub(r"\s*…+\s*", "... ", t)
    else:
        t = t.replace("~", " ")

    t = re.sub(r"\s+", " ", t).strip()
    return t


def _get_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def apply_vocal_mastering_mp3(mp3_bytes: bytes, cal: Dict[str, Any]) -> bytes:
    """Apply subtle warm, velvety, intimate close-mic vocal mastering via FFmpeg in memory."""
    if not mp3_bytes or not cal:
        return mp3_bytes

    warm_db = float(cal.get("warmth_gain_db", 3.4))
    cut_db = float(cal.get("presence_cut_db", -2.4))
    air_db = float(cal.get("air_gain_db", 2.6))
    comp_ratio = float(cal.get("comp_ratio", 2.6))
    reverb_decay = float(cal.get("reverb_decay", 0.075))

    # Balanced broadcast/intimate vocal chain: clean sub -> warm chest -> soften robotic 2.3k -> silky air -> gentle glue -> tiny close room
    af = (
        f"highpass=f=75,"
        f"equalizer=f=230:t=q:w=1.1:g={warm_db:.2f},"
        f"equalizer=f=2300:t=q:w=1.4:g={cut_db:.2f},"
        f"treble=g={air_db:.2f}:f=6500,"
        f"acompressor=threshold=-20dB:ratio={comp_ratio:.2f}:attack=15:release=140:makeup=2,"
        f"aecho=0.88:0.9:14:{reverb_decay:.3f},"
        f"alimiter=limit=0.94"
    )
    try:
        proc = subprocess.run(
            [
                _get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-af",
                af,
                "-c:a",
                "libmp3lame",
                "-b:a",
                "128k",
                "-f",
                "mp3",
                "pipe:1",
            ],
            input=mp3_bytes,
            capture_output=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except Exception:
        pass
    return mp3_bytes


async def synthesize_speech(
    text: str,
    voice: str = "en-US-EmmaMultilingualNeural",
    rate: str = "+0%",
    pitch: str = "-2Hz",
    emotion: str = "neutral",
    style_enabled: bool = True,
    style_preset: str = "akeno_learned",
    rvc_enabled: bool = False,
    rvc_model_name: str = "akeno",
    rvc_pitch_shift: int = 0,
    rvc_index_rate: float = 0.20,
    speech_lang: str = "auto",
) -> str:
    """Return base64-encoded MP3 audio bytes from Edge-TTS with optional RVC GPU conversion or DSP mastering."""
    use_style = bool(style_enabled) and (style_preset or "akeno_learned").lower() != "natural"
    cleaned = clean_text_for_tts(text, expressive_pauses=(use_style or rvc_enabled))
    if not cleaned:
        return ""

    raw_lang = (speech_lang or "auto").strip().lower()
    if raw_lang in ("", "auto"):
        eff_lang = detect_text_language(cleaned)
    else:
        eff_lang = raw_lang[:2]
    selected_voice = resolve_voice_for_language(voice, eff_lang)

    if rvc_enabled:
        # Apply subtle RVC-friendly emotional prosody so intonation stays expressive & natural
        base_r = _parse_signed_int(rate, "%")
        base_p = _parse_signed_int(pitch, "hz")
        er, ep = EMOTION_MODULATION.get((emotion or "neutral").lower(), (0, 0))
        lang_rate_adj = -3 if eff_lang == "ja" else (-2 if eff_lang == "en" else -2)
        comm_rate = f"{max(-18, min(12, base_r + er + lang_rate_adj)):+d}%"
        comm_pitch = f"{max(-10, min(8, base_p + ep)):+d}Hz"
        cal = {}
    else:
        comm_rate, comm_pitch, cal = resolve_voice_params(
            base_rate=rate,
            base_pitch=pitch,
            emotion=emotion,
            style_enabled=style_enabled,
            style_preset=style_preset,
        )

    communicate = edge_tts.Communicate(
        text=cleaned,
        voice=selected_voice,
        rate=comm_rate,
        pitch=comm_pitch,
    )
    chunks = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            chunks.extend(chunk["data"])
    if not chunks:
        return ""

    raw_mp3 = bytes(chunks)

    if rvc_enabled:
        try:
            from rvc_engine import get_rvc_converter

            conv = get_rvc_converter(rvc_model_name or "akeno")
            raw_mp3 = await asyncio.to_thread(
                conv.convert_mp3_bytes,
                raw_mp3,
                int(rvc_pitch_shift),
                float(rvc_index_rate),
                0.33,
                eff_lang,
            )
            return base64.b64encode(raw_mp3).decode("ascii")
        except Exception as exc:
            try:
                from rvc_engine import get_rvc_converter

                get_rvc_converter(rvc_model_name or "akeno").last_error = str(exc)[:200]
            except Exception:
                pass
            # Fall back cleanly to DSP mastering if RVC fails

    if use_style and cal:
        raw_mp3 = apply_vocal_mastering_mp3(raw_mp3, cal)
    return base64.b64encode(raw_mp3).decode("ascii")


def detect_wake_word(transcript: str, phrases_csv: str = "") -> Tuple[bool, str]:
    """Check if transcript contains Akeno's wake word and return (matched, remainder_command)."""
    raw = (transcript or "").strip()
    if not raw:
        return False, ""

    norm = re.sub(r"[^\w\s]", " ", raw.lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return False, ""

    candidates: List[str] = []
    if phrases_csv:
        for p in phrases_csv.split(","):
            cp = re.sub(r"\s+", " ", p.strip().lower())
            if cp and cp not in candidates:
                candidates.append(cp)

    for g in GREETING_PREFIXES:
        for v in AKENO_PHONETIC_VARIANTS:
            phrase = f"{g} {v}"
            if phrase not in candidates:
                candidates.append(phrase)
    for v in AKENO_PHONETIC_VARIANTS:
        if v != "keno" and v not in candidates:
            candidates.append(v)

    candidates.sort(key=len, reverse=True)

    for phrase in candidates:
        pattern = r"(?:^|\s)" + re.escape(phrase) + r"(?:\s+|$)"
        m = re.search(pattern, norm)
        if m:
            remainder = norm[m.end() :].strip()
            remainder = re.sub(r"^(?:tolong|coba|dong|ya|dong\s+tolong|bisa)\s+", "", remainder).strip()
            return True, remainder

    return False, ""


def convert_to_wav_16k(audio_bytes: bytes) -> bytes:
    """Convert uploaded WebM/OGG/M4A audio bytes to 16kHz mono PCM WAV via system ffmpeg."""
    proc = subprocess.run(
        [
            _get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=audio_bytes,
        capture_output=True,
        timeout=20,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"Konversi audio gagal: {err}")
    return proc.stdout


async def transcribe_audio_fast(
    audio_bytes: bytes,
    mime_type: str,
    cfg: Dict[str, Any],
) -> str:
    """Fast STT for short wake-word clips (avoids spending LLM tokens on background chatter)."""
    try:
        import speech_recognition as sr

        wav_bytes = convert_to_wav_16k(audio_bytes)
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = recognizer.record(source)
        return str(recognizer.recognize_google(audio, language="id-ID")).strip()
    except Exception:
        provider = str(cfg.get("provider", "gemini")).lower()
        openai_key = str(cfg.get("openai_api_key", "")).strip()
        if provider == "openai" and openai_key:
            try:
                return await transcribe_audio_fallback(audio_bytes, mime_type, cfg)
            except Exception:
                pass
        return ""


async def transcribe_audio_fallback(
    audio_bytes: bytes,
    mime_type: str,
    cfg: Dict[str, Any],
) -> str:
    """Transcribe mic audio via OpenAI Whisper (if configured) or SpeechRecognition Google ID fallback."""
    provider = str(cfg.get("provider", "gemini")).lower()
    openai_key = str(cfg.get("openai_api_key", "")).strip()

    if provider == "openai" and openai_key:
        base_url = str(cfg.get("openai_base_url", "https://api.openai.com/v1")).rstrip("/")
        ext = "webm"
        if "wav" in mime_type:
            ext = "wav"
        elif "ogg" in mime_type:
            ext = "ogg"
        elif "mp4" in mime_type or "m4a" in mime_type:
            ext = "m4a"
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{base_url}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    data={"model": "whisper-1", "language": "id"},
                    files={"file": (f"voice.{ext}", audio_bytes, mime_type or "audio/webm")},
                )
                if resp.status_code == 200:
                    return str(resp.json().get("text", "")).strip()
        except Exception:
            pass

    import speech_recognition as sr

    wav_bytes = convert_to_wav_16k(audio_bytes)
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        audio = recognizer.record(source)
    return str(recognizer.recognize_google(audio, language="id-ID")).strip()
