"""Voice engine: Edge-TTS neural synthesis, acoustic voice profile calibration,
expressive Indonesian prosody shaping, FFmpeg velvety vocal mastering DSP, and STT."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import edge_tts
import httpx

BACKEND_DIR = Path(__file__).resolve().parent
VOICE_PROFILE_PATH = BACKEND_DIR / "voice_profile.json"

_tts_http_clients: Dict[int, httpx.AsyncClient] = {}


def _get_tts_http_client() -> httpx.AsyncClient:
    loop_id = id(asyncio.get_running_loop())
    client = _tts_http_clients.get(loop_id)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=8.0),
            limits=httpx.Limits(max_keepalive_connections=12, max_connections=24, keepalive_expiry=60.0),
        )
        _tts_http_clients[loop_id] = client
    return client


async def close_tts_http_clients() -> None:
    clients = list(_tts_http_clients.values())
    _tts_http_clients.clear()
    for client in clients:
        try:
            if not client.is_closed:
                await client.aclose()
        except Exception:
            pass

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
    "angry": (+5, +3),
    "love": (-4, +1),
    "sad": (-6, -3),
    "blush_avert": (-3, +1),
    "blush_red": (+2, +2),
    "blush_curt": (+2, +1),
    "blush_bashful": (-2, +2),
    "blush_surprised": (+4, +3),
    "blush_embarrassed": (-4, 0),
    "blush_happy": (-1, +2),
    "blush_nervous": (+5, +3),
    "blush_counter": (+6, +4),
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


_OPENER_RE = re.compile(
    r"^(?:ara\s*ara|fufu+|huhu+|hmm+|hm|ah|eh|wah|oh\s+my|my\s+my|あらあら|ふふっ?|うふふ|ねえ|ねぇ|あら)\b[\s,\.~!…！。、]*$",
    flags=re.IGNORECASE,
)

_TSUNDERE_HUFF_RE = re.compile(
    r"^(?:hmph|ih|dih|e-?eh|b-?bukan|baka|ふんっ?|べ、別に|もうっ?|もー|えっ?)\b[\s,\.~!…！。、]*$",
    flags=re.IGNORECASE,
)


_SPEAKABLE_RE = re.compile(r"[A-Za-z0-9\u3040-\u30ff\u4e00-\u9fff]")


def _has_speakable_chars(text: str) -> bool:
    return bool(_SPEAKABLE_RE.search(text or ""))


def _split_expressive_clauses(text: str) -> List[str]:
    """Split text into natural spoken clauses keeping punctuation, dropping punctuation-only fragments."""
    t = re.sub(r"^[\s,\.…~]+", "", (text or "").strip())
    if not t or not _has_speakable_chars(t):
        return []

    # Separate leading playful openers or tsundere huffs like "Ara ara, ..." / "Hmph!" / "ふんっ、"
    clauses: List[str] = []
    lead = re.match(
        r"^((?:ara\s*ara|fufu+|huhu+|hmm+|oh\s+my|my\s+my|hmph|ih|dih|ふんっ?|もうっ?|もー|あらあら|ふふっ?|うふふ)[\s,\.~…、！!。]*)(.+)$",
        t,
        flags=re.IGNORECASE,
    )
    if lead:
        op = lead.group(1).strip()
        rest = re.sub(r"^[\s,\.…~]+", "", lead.group(2).strip())
        if _has_speakable_chars(op) and _has_speakable_chars(rest):
            clauses.append(op)
            t = rest

    # Split on sentence-ending punctuation & ellipses (Latin + Japanese)
    parts = re.split(r"(?<=[?!？！。])\s+|(?<=\.{3})\s+", t)
    for p in parts:
        p = re.sub(r"^[\s,\.…~]+", "", p.strip())
        if not p or not _has_speakable_chars(p):
            continue
        # Further split Japanese sentences with no spaces after 。？！
        sub_parts = re.split(r"(?<=[。？！])(?=\S)", p)
        for sp in sub_parts:
            sp = re.sub(r"^[\s,\.…~]+", "", sp.strip())
            if sp and _has_speakable_chars(sp):
                clauses.append(sp)

    # Split long single-sentence clauses on commas (Japanese `、` or Latin `, `) for melodic anime cadence
    if len(clauses) == 1 and len(clauses[0]) > 22:
        c0 = clauses[0]
        raw_parts = [re.sub(r"^[\s,\.…~、]+", "", cp.strip()) for cp in re.split(r"(?<=[、])\s*|(?<=,)\s+", c0)]
        raw_parts = [cp for cp in raw_parts if cp and _has_speakable_chars(cp)]
        # Merge tiny stutter fragments (e.g. "べ、" or "I,") into the next clause so delivery stays natural
        merged_parts: List[str] = []
        buf = ""
        for cp in raw_parts:
            piece = (buf + cp) if buf else cp
            if len(piece.rstrip("、, ")) <= 3 and cp is not raw_parts[-1]:
                buf = piece
            else:
                merged_parts.append(piece)
                buf = ""
        if buf:
            if merged_parts:
                merged_parts[-1] += buf
            else:
                merged_parts.append(buf)
        if len(merged_parts) > 1:
            clauses = merged_parts

    # Cap to max 3 clauses so Edge-TTS never throttles concurrent WebSockets
    if len(clauses) > 3:
        clauses = clauses[:2] + [" ".join(clauses[2:])]
    return clauses or [t]


def _clause_prosody(
    clause: str,
    idx: int,
    total: int,
    emotion: str,
    eff_lang: str,
    base_rate: int,
    base_pitch: int,
    rvc_mode: bool = True,
    personality_mode: str = "onee_san",
) -> Tuple[str, str, int]:
    """Compute natural (rate_str, pitch_str, trailing_pause_ms) for a single spoken clause."""
    er, ep = EMOTION_MODULATION.get((emotion or "neutral").lower(), (0, 0))
    pm = (personality_mode or "onee_san").strip().lower()
    lang_rate_adj = -3 if eff_lang == "ja" else (-2 if eff_lang == "en" else -2)
    c_strip = clause.strip()

    rate_adj = base_rate + er + lang_rate_adj + (2 if pm == "tsundere" else 0)
    pitch_adj = base_pitch + ep + (2 if pm == "tsundere" else 0)
    pause_ms = 160

    if _TSUNDERE_HUFF_RE.match(c_strip):
        rate_adj += 5
        pitch_adj += 10
        pause_ms = 175
    elif _OPENER_RE.match(c_strip):
        rate_adj -= 7
        pitch_adj -= 2
        pause_ms = 210
    elif c_strip.endswith(("?", "？")):
        rate_adj += 2
        pitch_adj += 11
        pause_ms = 220
    elif c_strip.endswith(("!", "！")):
        rate_adj += 4
        pitch_adj += 9
        pause_ms = 195
    elif c_strip.endswith(("...", "…")):
        rate_adj -= 5
        pitch_adj -= 4
        pause_ms = 240
    elif total > 1:
        # Lively anime rise-and-fall cadence across multi-clause statements
        if idx % 2 == 0:
            pitch_adj += 4
            rate_adj += 1
        else:
            pitch_adj -= 3
            rate_adj -= 2
        pause_ms = 170

    if idx == total - 1:
        pause_ms = 0

    if rvc_mode:
        r_str = f"{max(-22, min(18, rate_adj)):+d}%"
        p_str = f"{max(-18, min(22, pitch_adj)):+d}Hz"
    else:
        r_str = f"{max(-28, min(18, rate_adj)):+d}%"
        p_str = f"{max(-20, min(24, pitch_adj)):+d}Hz"
    return r_str, p_str, pause_ms


def _stitch_mp3_clauses_to_mp3(segments: List[Tuple[bytes, int]]) -> bytes:
    """Decode MP3 clause buffers to 24kHz mono PCM, add tiny 6ms anti-click ramps & natural pauses, encode MP3."""
    valid = [(b, pause) for b, pause in segments if b]
    if not valid:
        return b""
    if len(valid) == 1:
        return valid[0][0]

    import wave
    import numpy as np

    ffmpeg_exe = _get_ffmpeg_exe()
    sr = 24000
    ramp = int(sr * 0.006)
    pcm_parts: List[np.ndarray] = []

    for mp3_b, pause_ms in valid:
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-ac",
                "1",
                "-ar",
                str(sr),
                "-sample_fmt",
                "s16",
                "-f",
                "wav",
                "pipe:1",
            ],
            input=mp3_b,
            capture_output=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not proc.stdout:
            continue
        with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if len(arr) > ramp * 2:
            fade_in = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            fade_out = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
            arr[:ramp] *= fade_in
            arr[-ramp:] *= fade_out
        pcm_parts.append(arr)
        if pause_ms > 0:
            pcm_parts.append(np.zeros(int(sr * (pause_ms / 1000.0)), dtype=np.float32))

    if not pcm_parts:
        return valid[0][0]

    full_pcm = np.clip(np.concatenate(pcm_parts), -32768, 32767).astype(np.int16)
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(full_pcm.tobytes())

    enc = subprocess.run(
        [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        input=wav_buf.getvalue(),
        capture_output=True,
        timeout=20,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if enc.returncode == 0 and enc.stdout:
        return enc.stdout
    return valid[0][0]


async def _synth_edge_chunk(text: str, voice: str, rate: str, pitch: str) -> bytes:
    if not _has_speakable_chars(text):
        return b""
    for attempt in range(2):
        try:
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice,
                rate=rate,
                pitch=pitch,
            )
            chunks = bytearray()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    chunks.extend(chunk["data"])
            if chunks:
                return bytes(chunks)
        except Exception:
            if attempt == 0:
                await asyncio.sleep(0.3)
    return b""


def _normalize_ninerouter_v1(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        return "http://127.0.0.1:20128/v1"
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


def _is_mp3_bytes(data: bytes) -> bool:
    if len(data) < 3:
        return False
    return data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)


def _ensure_mp3_bytes(audio_bytes: bytes) -> bytes:
    """Convert non-MP3 bytes (e.g. WAV from Gemini TTS) to 192kbps MP3 via FFmpeg."""
    if not audio_bytes or _is_mp3_bytes(audio_bytes):
        return audio_bytes
    try:
        proc = subprocess.run(
            [
                _get_ffmpeg_exe(),
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-c:a",
                "libmp3lame",
                "-q:a",
                "4",
                "-compression_level",
                "5",
                "-f",
                "mp3",
                "pipe:1",
            ],
            input=audio_bytes,
            capture_output=True,
            timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except Exception:
        pass
    return audio_bytes


async def list_ninerouter_tts_models(base_url: str, api_key: str = "") -> Dict[str, Any]:
    """Discover available TTS models & voices from 9Router /v1/models/tts and /v1/audio/voices."""
    base = _normalize_ninerouter_v1(base_url)
    headers: Dict[str, str] = {}
    if (api_key or "").strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    models: List[str] = []
    seen: set[str] = set()

    def _add(mid: str) -> None:
        s = (mid or "").strip()
        if s and s not in seen:
            seen.add(s)
            models.append(s)

    try:
        client = _get_tts_http_client()
        resp = await client.get(f"{base}/models/tts", headers=headers, timeout=8.0)
        if resp.status_code != 200:
            return {
                "ok": False,
                "running": True,
                "url": base,
                "models": [],
                "error": f"HTTP {resp.status_code} dari {base}/models/tts",
            }
        data = resp.json().get("data", []) or []
        raw_ids = [str(item.get("id", "")).strip() for item in data if isinstance(item, dict)]
        # Prefer gemini/gemini-3.1-flash-tts-preview first if available
        preferred = "gemini/gemini-3.1-flash-tts-preview"
        if preferred in raw_ids:
            _add(preferred)
        for rid in raw_ids:
            _add(rid)

        for provider in ("elevenlabs", "deepgram", "inworld"):
            try:
                vr = await client.get(
                    f"{base}/audio/voices",
                    params={"provider": provider},
                    headers=headers,
                    timeout=8.0,
                )
                if vr.status_code == 200:
                    vdata = vr.json().get("data", []) or []
                    for item in vdata:
                        if isinstance(item, dict) and item.get("model"):
                            _add(str(item["model"]))
            except Exception:
                continue
    except Exception as exc:
        return {
            "ok": False,
            "running": False,
            "url": base,
            "models": [],
            "error": f"Tidak dapat menghubungi 9Router ({base}): {str(exc)[:140]}",
        }

    for fb in ("google-tts/id", "google-tts/ja", "google-tts/en"):
        _add(fb)

    return {"ok": True, "running": True, "url": base, "models": models}


async def synthesize_ninerouter_tts(
    text: str,
    base_url: str,
    api_key: str = "",
    model: str = "gemini/gemini-3.1-flash-tts-preview",
    timeout: float = 25.0,
) -> bytes:
    """Synthesize speech via 9Router POST /v1/audio/speech using strictly {model, input}."""
    m = (model or "").strip()
    if not _has_speakable_chars(text) or not m:
        return b""

    base = _normalize_ninerouter_v1(base_url)
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if (api_key or "").strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    client = _get_tts_http_client()
    resp = await client.post(
        f"{base}/audio/speech",
        headers=headers,
        json={"model": m, "input": text},
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:160]}")

    ctype = str(resp.headers.get("content-type", "")).lower()
    if "application/json" in ctype:
        payload = resp.json()
        b64 = str(payload.get("audio", "") or "").strip()
        audio_bytes = base64.b64decode(b64) if b64 else b""
    else:
        audio_bytes = resp.content

    if len(audio_bytes) <= 256:
        raise RuntimeError("9Router TTS returned empty audio")
    return audio_bytes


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
    personality_mode: str = "onee_san",
    tts_provider: str = "edge",
    ninerouter_url: str = "http://127.0.0.1:20128/v1",
    ninerouter_api_key: str = "",
    ninerouter_tts_model: str = "gemini/gemini-3.1-flash-tts-preview",
) -> str:
    """Return base64-encoded MP3 audio bytes via 9Router TTS or Edge-TTS + optional RVC GPU conversion."""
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

    clauses = _split_expressive_clauses(cleaned)
    last_clause = clauses[-1].strip() if clauses else cleaned
    is_question = last_clause.endswith(("?", "？"))
    is_exclaim = last_clause.endswith(("!", "！"))

    raw_mp3 = b""
    cal: Dict[str, Any] = {}

    if (tts_provider or "edge").strip().lower() == "9router" and (ninerouter_tts_model or "").strip():
        if not rvc_enabled and use_style:
            _, _, cal = resolve_voice_params(
                base_rate=rate,
                base_pitch=pitch,
                emotion=emotion,
                style_enabled=style_enabled,
                style_preset=style_preset,
            )
        try:
            raw_mp3 = await synthesize_ninerouter_tts(
                cleaned,
                base_url=ninerouter_url,
                api_key=ninerouter_api_key,
                model=ninerouter_tts_model.strip(),
            )
        except Exception as exc:
            print(f"[9ROUTER_TTS_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            raw_mp3 = b""

    if not raw_mp3:
        if rvc_enabled:
            base_r = _parse_signed_int(rate, "%")
            base_p = _parse_signed_int(pitch, "hz")
            cal = {}
            tasks = []
            pauses: List[int] = []
            for idx, cl in enumerate(clauses):
                cr, cp, pause_ms = _clause_prosody(cl, idx, len(clauses), emotion, eff_lang, base_r, base_p, rvc_mode=True, personality_mode=personality_mode)
                tasks.append(_synth_edge_chunk(cl, selected_voice, cr, cp))
                pauses.append(pause_ms)
            results = await asyncio.gather(*tasks, return_exceptions=True)
            valid_pairs = [(res, p) for res, p in zip(results, pauses) if isinstance(res, (bytes, bytearray)) and res]
            raw_mp3 = await asyncio.to_thread(_stitch_mp3_clauses_to_mp3, valid_pairs) if valid_pairs else b""
        else:
            comm_rate, comm_pitch, cal = resolve_voice_params(
                base_rate=rate,
                base_pitch=pitch,
                emotion=emotion,
                style_enabled=style_enabled,
                style_preset=style_preset,
            )
            base_r = _parse_signed_int(comm_rate, "%")
            base_p = _parse_signed_int(comm_pitch, "hz")
            if use_style and len(clauses) > 1:
                tasks = []
                pauses = []
                for idx, cl in enumerate(clauses):
                    cr, cp, pause_ms = _clause_prosody(cl, idx, len(clauses), "neutral", eff_lang, base_r, base_p, rvc_mode=False, personality_mode=personality_mode)
                    tasks.append(_synth_edge_chunk(cl, selected_voice, cr, cp))
                    pauses.append(pause_ms)
                results = await asyncio.gather(*tasks, return_exceptions=True)
                valid_pairs = [(res, p) for res, p in zip(results, pauses) if isinstance(res, (bytes, bytearray)) and res]
                raw_mp3 = await asyncio.to_thread(_stitch_mp3_clauses_to_mp3, valid_pairs) if valid_pairs else b""
            else:
                raw_mp3 = await _synth_edge_chunk(cleaned, selected_voice, comm_rate, comm_pitch)

    # Bulletproof fallback: if clause batch yielded empty bytes, retry full cleaned line once
    if not raw_mp3:
        raw_mp3 = await _synth_edge_chunk(cleaned, selected_voice, "+0%", "+0Hz")
    if not raw_mp3:
        fb_voice = "ja-JP-NanamiNeural" if eff_lang == "ja" else ("en-US-AriaNeural" if eff_lang == "en" else "id-ID-GadisNeural")
        if fb_voice != selected_voice:
            raw_mp3 = await _synth_edge_chunk(cleaned, fb_voice, "+0%", "+0Hz")
    if not raw_mp3:
        return ""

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
                emotion,
                is_question,
                is_exclaim,
                use_style,
                personality_mode,
            )
            return base64.b64encode(raw_mp3).decode("ascii")
        except Exception as exc:
            try:
                from rvc_engine import get_rvc_converter

                get_rvc_converter(rvc_model_name or "akeno").last_error = str(exc)[:200]
            except Exception:
                pass
            # Fall back cleanly to DSP mastering if RVC fails

    raw_mp3 = await asyncio.to_thread(_ensure_mp3_bytes, raw_mp3)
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
