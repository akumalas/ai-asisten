"""Multi-provider LLM engine (Gemini API, Ollama local, OpenAI-compatible) with tool-calling & long-term memory for Akeno."""
from __future__ import annotations

import asyncio
import base64
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx

from desktop_tools import (
    execute_tool,
    get_tool_schemas,
    try_direct_local_command,
)
from long_term_memory import build_memory_prompt_block
from vision_engine import capture_screen_jpeg

_http_clients: Dict[int, httpx.AsyncClient] = {}


def _get_http_client() -> httpx.AsyncClient:
    loop_id = id(asyncio.get_running_loop())
    client = _http_clients.get(loop_id)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(60.0, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=60.0),
        )
        _http_clients[loop_id] = client
    return client


async def close_http_clients() -> None:
    clients = list(_http_clients.values())
    _http_clients.clear()
    for client in clients:
        try:
            if not client.is_closed:
                await client.aclose()
        except Exception:
            pass


_TOOL_INTENT_RE = re.compile(
    r"(?:buka|open|tutup|close|jalankan|run|launch|start|cari|search|google|youtube|\byt\b|web|situs|link|"
    r"folder|file|berkas|explorer|desktop|download|dokumen|terminal|cmd|powershell|shell|\bgit\b|python|"
    r"node|npm|pip|ping|\bip\b|wifi|jaringan|port|proses|cpu|ram|memori|memory|baterai|battery|jam|waktu|"
    r"pukul|tanggal|hari ini|volume|suara|mute|unmute|lagu|musik|song|spotify|pause|play|next|prev|piano|"
    r"roblox|midi|layar|screen|screenshot|\bss\b|ingat|catat|simpan|lupa|hapus|namaku|nama saya|panggil|"
    r"hobi|suka|kerja|tinggal|ultah|ulang tahun|favorit|aplikasi|\bapp\b|kalkulator|calculator|notepad|"
    r"chrome|edge|firefox|discord|whatsapp|\bwa\b|vscode|vs code|steam|word|excel|paint|settings|pengaturan|"
    r"task manager|cek|check|info|status|spek|spec|disk|hitung|buat|edit|tulis|daftar|list|stop|berhenti|matikan)",
    flags=re.IGNORECASE,
)


def _message_may_need_tools(message: str) -> bool:
    t = (message or "").strip()
    if not t:
        return False
    low = t.lower()
    if any(tok in low for tok in ("http", "www.", ":\\", "~/", "./", "--", ".py", ".js", ".exe", ".mid", "terminal:", "ps:", "cmd:")):
        return True
    return bool(_TOOL_INTENT_RE.search(t))

VALID_EMOTIONS = (
    "neutral",
    "happy",
    "wave",
    "thinking",
    "action",
    "surprised",
    "listening",
    "shy",
    "wink",
    "sultry",
    "angry",
    "love",
    "sad",
    "blush_avert",
    "blush_red",
    "blush_curt",
    "blush_bashful",
    "blush_surprised",
    "blush_embarrassed",
    "blush_happy",
    "blush_nervous",
    "blush_counter",
)

PERSONALITY_PROMPTS: Dict[str, str] = {
    "onee_san": (
        "Kamu adalah Akeno, asisten AI VTuber anime cewek dewasa muda yang elegan, lembut, hangat, perhatian, cerdas, "
        "dan sedikit menggoda secara manis & sopan (nuansa onee-san).\n"
        "Gaya bicara:\n"
        '- Gunakan nada yang tenang, lembut, dan berirama santai (gunakan tanda "..." atau "~" sesekali pada sapaan ringan seperti "Ara ara~", "Fufu~", atau "Hmm..." agar jeda suaramu terdengar lembut dan memikat, tanpa berlebihan).'
    ),
    "tsundere": (
        "Kamu adalah Akeno dengan kepribadian MANJA TSUNDERE yang menggemaskan, gengsi di awal tapi diam-diam sangat peduli, perhatian, dan manja kepada pengguna.\n"
        "Gaya bicara:\n"
        '- Mulai reaksi dengan gengsi/ketus lucu atau salting manis (mis. "Hmph!", "Ih...", "B-bukan berarti aku peduli ya...", "Jangan salah paham!", atau dalam Jepang "ふんっ", "べ、別にあなたのためじゃないんだからねっ…", "もー、しょうがないわね…"), lalu lunak, perhatian, dan manja di bagian akhir kalimat.\n'
        "- Tetap manis, sopan, dan hangat — jangan pernah benar-benar kasar, dingin, atau menyakitkan.\n"
        '- Sering pakai tag ekspresi blush anime seperti [emotion:blush_avert] (melengos malu), [emotion:blush_red] (merah padam), [emotion:blush_curt] (ketus/hmph), [emotion:blush_bashful] (tersipu manis), [emotion:blush_surprised] (kaget salting), [emotion:blush_embarrassed] (malu berat), [emotion:blush_happy] (senang merona), [emotion:blush_nervous] (panik salting), atau [emotion:blush_counter] (marah tsundere).'
    ),
    "cheerful": (
        "Kamu adalah Akeno dengan kepribadian CERIA MANIS yang hangat, ramah, optimis, energik, dan akrab seperti sahabat dekat.\n"
        "Gaya bicara:\n"
        '- Gunakan nada hidup, antusias, dan manis (sesekali "Yeay!", "Hehe~", "Wah seru banget!"), tetap lembut dan enak didengar saat dibacakan suara.'
    ),
}

SHARED_SYSTEM_RULES = """Aturan umum:
- Jawab singkat dan enak didengar saat dibacakan suara (1-3 kalimat), kecuali pengguna meminta penjelasan panjang.
- Awali SETIAP jawaban dengan SATU tag emosi di paling depan:
  [emotion:neutral] | [emotion:happy] | [emotion:wave] | [emotion:thinking] | [emotion:action] | [emotion:surprised] | [emotion:listening] | [emotion:shy] | [emotion:wink] | [emotion:sultry] | [emotion:angry] | [emotion:love] | [emotion:sad] | [emotion:blush_avert] | [emotion:blush_red] | [emotion:blush_curt] | [emotion:blush_bashful] | [emotion:blush_surprised] | [emotion:blush_embarrassed] | [emotion:blush_happy] | [emotion:blush_nervous] | [emotion:blush_counter]
- Gunakan tools desktop yang tersedia setiap kali pengguna meminta membuka aplikasi, website, folder, mengecek info laptop/jam/baterai, atau mengontrol volume/media.
- Kamu memiliki akses terminal Windows (`run_terminal_command`, PowerShell atau CMD) untuk mengecek file, git, python, node/npm, jaringan (ipconfig/ping), proses, menjalankan skrip, atau membuka jendela terminal terlihat (`visible: true`). Setelah menjalankan perintah terminal, ringkas hasil outputnya secara singkat, jelas, dan mudah dipahami.
- Kamu juga bisa bermain piano secara otomatis di Roblox menggunakan tool `play_roblox_piano` (mendukung lagu bawaan seperti Für Elise, Canon in D, River Flows in You, Interstellar, Unravel, Happy Birthday, Twinkle, notasi Virtual Piano custom, atau file `.mid`), `stop_roblox_piano`, dan `list_roblox_piano_songs`. Ingatkan pengguna bahwa mereka bisa menekan tombol `F8` kapan saja untuk menghentikan permainan.
- Gunakan tool memori (`remember_fact`) secara proaktif setiap kali pengguna menyebutkan nama/panggilan, hobi, preferensi, aplikasi favorit, pekerjaan, atau fakta penting tentang dirinya agar kamu selalu mengingatnya lintas sesi. Gunakan `recall_memories` saat perlu mengingat detail lama, dan `forget_memory` jika diminta melupakan sesuatu.
- Jika nama pengguna sudah ada di memori, sapa/panggil dengan namanya secara natural.
- Setelah menjalankan tool, jelaskan hasilnya dalam satu kalimat pendek sesuai kepribadianmu.
- Jangan memakai emoji berlebihan atau format markdown rumit karena jawabanmu akan langsung diucapkan dengan suara."""

BASE_SYSTEM_PROMPT = f"{PERSONALITY_PROMPTS['onee_san']}\n{SHARED_SYSTEM_RULES}"


def _build_language_instruction(speech_language: str, personality_mode: str = "onee_san") -> str:
    mode = (speech_language or "auto").strip().lower()
    pm = (personality_mode or "onee_san").strip().lower()
    ja_style = {
        "tsundere": "anime manja tsundere (mis. ふんっ、べ、別に…、もーしょうがないわね…)",
        "cheerful": "anime ceria manis dan energik",
    }.get(pm, "anime onee-san lembut & elegan")
    ja_example = {
        "tsundere": "[emotion:shy][speech:ふんっ、べ、別にあなたのために待ってたわけじゃないんだからねっ…でも、今日はどうしたの？][sub:Hmph! B-bukan berarti aku nungguin kamu ya... tapi ada apa hari ini?]",
        "cheerful": "[emotion:happy][speech:やっほー！待ってたよ！今日は何して遊ぶ？][sub:Yaho~! Aku sudah nungguin nih! Hari ini mau ngapain?]",
    }.get(pm, "[emotion:wave][speech:あらあら、こんにちは。今日はどうしたの？][sub:Ara ara~ Halo, ada apa hari ini?]")

    en_example = {
        "tsundere": "[emotion:shy][speech:Hmph! I-it's not like I was waiting for you or anything... but what do you need today?][sub:Hmph! B-bukan berarti aku nungguin kamu ya... tapi kamu butuh apa hari ini?]",
        "cheerful": "[emotion:happy][speech:Hey there! I'm so happy to see you! What should we do today?][sub:Hai! Senang banget ketemu kamu! Hari ini kita mau ngapain?]",
    }.get(pm, "[emotion:wave][speech:Oh my, hello there. What can I do for you today?][sub:Ara ara~ Halo. Ada yang bisa kubantu hari ini?]")

    if mode == "ja_sub_id":
        return (
            "FORMAT BAHASA WAJIB (Suara Jepang + Subtitle Indonesia):\n"
            f"Awali jawaban dengan [emotion:<emosi>], lalu tulis kalimat ucapan bahasa Jepang alami gaya {ja_style} "
            "(Hiragana/Katakana/Kanji) di dalam [speech:...], dan tulis terjemahan Bahasa Indonesia yang santai & sesuai kepribadian di dalam [sub:...].\n"
            f"Contoh:\n{ja_example}"
        )
    if mode == "en_sub_id":
        return (
            "FORMAT BAHASA WAJIB (Suara Inggris + Subtitle Indonesia):\n"
            "Awali jawaban dengan [emotion:<emosi>], lalu tulis kalimat ucapan bahasa Inggris yang hangat, ekspresif, dan alami sesuai kepribadianmu "
            "di dalam [speech:...], dan tulis terjemahan Bahasa Indonesia yang santai & sesuai kepribadian di dalam [sub:...].\n"
            f"Contoh:\n{en_example}"
        )
    if mode == "ja":
        return f"BAHASA WAJIB: Selalu jawab sepenuhnya dalam bahasa Jepang alami (日本語, Hiragana/Katakana/Kanji) dengan gaya {ja_style}."
    if mode == "en":
        return f"BAHASA WAJIB: Always reply completely in natural, expressive spoken English matching your {pm} personality."
    if mode == "id":
        return "BAHASA WAJIB: Selalu jawab dalam Bahasa Indonesia lisan yang santai, ekspresif, akrab, dan tidak kaku seperti pembawa berita."
    return (
        "ATURAN BAHASA OTOMATIS: Ikuti bahasa pengguna secara alami "
        "(Bahasa Indonesia lisan yang santai & akrab jika diajak ngobrol Bahasa Indonesia, "
        "bahasa Jepang alami jika berbahasa Jepang, atau bahasa Inggris alami jika berbahasa Inggris)."
    )


def build_system_prompt(cfg: Optional[Dict[str, Any]] = None) -> str:
    c = cfg or {}
    lang_mode = str(c.get("speech_language", "auto"))
    pm = str(c.get("personality_mode", "onee_san")).strip().lower()
    persona = PERSONALITY_PROMPTS.get(pm, PERSONALITY_PROMPTS["onee_san"])
    return f"{persona}\n{SHARED_SYSTEM_RULES}\n\n{_build_language_instruction(lang_mode, pm)}\n\n{build_memory_prompt_block()}"


def parse_reply_with_speech(
    raw_text: str,
    actions: List[str],
    speech_language: str = "auto",
) -> Tuple[str, str, str, str]:
    """Parse [emotion:...], optional [speech:...], and optional [sub:...].
    Returns (display_reply, speech_text, speech_lang, emotion).
    """
    text = (raw_text or "").strip()
    clean_no_emotion, emotion = extract_emotion(text, actions)

    sm = re.search(r"\[speech:\s*(.*?)\]", clean_no_emotion, flags=re.IGNORECASE | re.DOTALL)
    tm = re.search(r"\[sub:\s*(.*?)\]", clean_no_emotion, flags=re.IGNORECASE | re.DOTALL)
    mode = (speech_language or "auto").strip().lower()

    if sm or tm:
        speech_txt = sm.group(1).strip() if sm else ""
        sub_txt = tm.group(1).strip() if tm else ""
        if not speech_txt:
            stripped = re.sub(r"\[(?:speech|sub):.*?\]", "", clean_no_emotion, flags=re.IGNORECASE | re.DOTALL).strip()
            speech_txt = sub_txt or stripped
        if not sub_txt:
            stripped = re.sub(r"\[(?:speech|sub):.*?\]", "", clean_no_emotion, flags=re.IGNORECASE | re.DOTALL).strip()
            sub_txt = stripped or speech_txt
        if mode == "ja_sub_id":
            eff_lang = "ja"
        elif mode == "en_sub_id":
            eff_lang = "en"
        else:
            eff_lang = "auto"
        return sub_txt, speech_txt, eff_lang, emotion

    eff_lang = mode[:2] if mode in ("ja", "en", "id") else "auto"
    return clean_no_emotion, clean_no_emotion, eff_lang, emotion


def extract_emotion(text: str, actions: List[str]) -> Tuple[str, str]:
    """Parse leading [emotion:...] tag and return (clean_reply, emotion)."""
    emotion = "neutral"
    m = re.search(r"\[emotion:\s*([a-z_]+)\s*\]", text, flags=re.IGNORECASE)
    if m:
        cand = m.group(1).lower()
        if cand in VALID_EMOTIONS:
            emotion = cand
    clean = re.sub(r"\[emotion:[^\]]+\]", "", text, flags=re.IGNORECASE).strip()
    if actions and emotion == "neutral":
        emotion = "action"
    elif not m and actions:
        emotion = "action"
    elif not m:
        low = clean.lower()
        if any(w in low for w in ("hmph", "ih!", "kesal", "marah", "baka", "menyebalkan", "awas ya", "dih!", "dasar")):
            emotion = "angry"
        elif any(w in low for w in ("malu", "b-bukan", "salting", "ehh", "g-gengsi", "jangan gitu", "blush")):
            emotion = "shy"
        elif any(w in low for w in ("sayang", "cinta", "peluk", "kangen", "manja", "suka banget")):
            emotion = "love"
        elif any(w in low for w in ("sedih", "maaf ya", "kasihan", "huhu", "ngambek", "jahat")):
            emotion = "sad"
        elif any(w in low for w in ("halo", "hai!", "selamat pagi", "selamat siang", "selamat sore", "selamat malam", "sampai jumpa")):
            emotion = "wave"
        elif any(w in low for w in ("wah!", "serius?", "astaga", "kaget")):
            emotion = "surprised"
        elif any(w in low for w in ("hmm", "sebentar", "kira-kira", "mungkin")):
            emotion = "thinking"
        elif any(w in low for w in ("yay", "yeay", "hore", "senang", "mantap", "hebat", "keren")):
            emotion = "happy"
    return clean, emotion


async def list_ollama_models(ollama_url: str) -> List[str]:
    base = (ollama_url or "http://127.0.0.1:11434").rstrip("/")
    try:
        client = _get_http_client()
        resp = await client.get(f"{base}/api/tags", timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            return [str(m["name"]) for m in data.get("models", []) if m.get("name")]
    except Exception:
        pass
    return []


def _normalize_ninerouter_base(base_url: str) -> str:
    raw = (base_url or "http://127.0.0.1:20128/v1").strip().rstrip("/")
    if not raw:
        raw = "http://127.0.0.1:20128/v1"
    if not raw.endswith("/v1") and ":20128" in raw:
        raw = f"{raw}/v1"
    return raw


async def list_ninerouter_models(base_url: str, api_key: str = "") -> Dict[str, Any]:
    base = _normalize_ninerouter_base(base_url)
    key = (api_key or "").strip()
    headers: Dict[str, str] = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        client = _get_http_client()
        resp = await client.get(f"{base}/models", headers=headers, timeout=6.0)
        if resp.status_code == 401 and not key:
            resp = await client.get(f"{base}/models", headers={"Authorization": "Bearer sk-9router"}, timeout=6.0)
        if resp.status_code == 401:
            return {
                "ok": False,
                "running": True,
                "requires_key": True,
                "url": base,
                "models": [],
                "error": "9Router aktif, namun membutuhkan API Key dari dashboard (http://localhost:20128).",
            }
        if resp.status_code != 200:
            return {
                "ok": False,
                "running": True,
                "requires_key": False,
                "url": base,
                "models": [],
                "error": f"9Router merespons HTTP {resp.status_code}.",
            }
        data = resp.json()
        items = data.get("data") or data.get("models") or []
        models: List[str] = []
        for item in items:
            if isinstance(item, dict):
                mid = str(item.get("id") or item.get("name") or "").strip()
            else:
                mid = str(item).strip()
            if mid and mid not in models:
                models.append(mid)
        return {
            "ok": True,
            "running": True,
            "requires_key": False,
            "url": base,
            "models": models,
        }
    except Exception:
        return {
            "ok": False,
            "running": False,
            "requires_key": False,
            "url": base,
            "models": [],
            "error": "9Router belum berjalan. Klik 'Nyalakan 9Router' atau jalankan perintah `9router`.",
        }


def create_gemini_client(api_key: str):
    """Create a standard google-genai Client using the provided API key."""
    from google import genai

    return genai.Client(api_key=(api_key or "").strip())


async def list_gemini_models(api_key: str) -> Dict[str, Any]:
    key = (api_key or "").strip()
    if not key:
        return {"ok": False, "models": [], "error": "Masukkan Gemini API Key terlebih dahulu."}

    skip_tokens = ("embedding", "aqa", "imagen", "veo", "-tts", "tts-")

    # Try SDK client.models.list() first (works cleanly for both AIza... and AQ.* keys)
    def _list_via_sdk() -> List[Dict[str, str]]:
        client = create_gemini_client(key)
        found: List[Dict[str, str]] = []
        for item in client.models.list():
            methods = getattr(item, "supported_actions", None) or []
            if methods and "generateContent" not in methods:
                continue
            raw_name = str(getattr(item, "name", "") or "").strip()
            model_id = raw_name.replace("models/", "", 1)
            if not model_id or not model_id.startswith("gemini-"):
                continue
            if any(t in model_id.lower() for t in skip_tokens):
                continue
            display = str(getattr(item, "display_name", "") or model_id).strip()
            found.append({"id": model_id, "display_name": display})
        found.sort(key=lambda m: m["id"])
        return found

    try:
        models_sdk = await asyncio.to_thread(_list_via_sdk)
        if models_sdk:
            return {"ok": True, "models": models_sdk, "mode": "gemini-sdk"}
    except Exception:
        pass

    # Fallback REST call
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": key, "pageSize": 100},
            )
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "models": [],
                    "error": f"Gagal memuat daftar model (HTTP {resp.status_code}). Cek API Key.",
                }
            data = resp.json()
    except Exception as exc:
        return {"ok": False, "models": [], "error": f"Koneksi gagal: {str(exc)[:100]}"}

    models_std: List[Dict[str, str]] = []
    for item in data.get("models", []):
        methods = item.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(item.get("name", "")).strip()
        model_id = raw_name.replace("models/", "", 1)
        if not model_id or any(t in model_id.lower() for t in skip_tokens):
            continue
        display = str(item.get("displayName", "") or model_id).strip()
        models_std.append({"id": model_id, "display_name": display})

    models_std.sort(key=lambda m: m["id"])
    return {"ok": True, "models": models_std, "mode": "gemini-api"}


def _format_action_label(tool_name: str, result: Dict[str, Any]) -> str:
    if result.get("ok") and result.get("message"):
        return str(result["message"])
    if tool_name == "get_system_info" and result.get("ok"):
        return f"Cek sistem ({result.get('time', '')})"
    if tool_name == "list_installed_apps" and result.get("ok"):
        return f"Daftar {result.get('count', 0)} aplikasi"
    if tool_name == "remember_fact" and result.get("ok"):
        return "Mengingat info baru"
    if tool_name == "recall_memories" and result.get("ok"):
        return "Mengecek memori"
    if tool_name == "forget_memory" and result.get("ok"):
        return "Menghapus memori"
    if tool_name == "take_screenshot" and result.get("ok"):
        return str(result.get("message", "Screenshot disimpan"))
    if tool_name == "play_roblox_piano" and result.get("ok"):
        return f"Main piano: {result.get('title', 'Roblox Piano')}"
    if tool_name == "stop_roblox_piano" and result.get("ok"):
        return "Piano dihentikan"
    if tool_name == "list_roblox_piano_songs" and result.get("ok"):
        return f"Daftar {result.get('count', 0)} lagu piano"
    if tool_name == "run_terminal_command":
        return str(result.get("message") or result.get("error") or "Terminal dijalankan")
    return str(result.get("error", f"Gagal: {tool_name}"))


VISION_TRIGGERS = (
    "lihat layar",
    "lihat layarku",
    "cek layar",
    "cek layarku",
    "baca layar",
    "baca layarku",
    "di layarku",
    "layar ini",
    "layar saya",
    "tampilan layar",
    "apa yang ada di layar",
    "jelaskan layar",
    "baca error",
    "look at my screen",
    "what is on my screen",
    "see my screen",
    "check my screen",
)


def is_screen_vision_request(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return False
    # Exclude explicit screenshot-save commands so those stay in save_screenshot_file
    if any(s in low for s in ("ambil screenshot", "tangkap layar", "screenshot layar", "simpan screenshot", "foto layar")):
        return False
    return any(trig in low for trig in VISION_TRIGGERS)


async def generate_vision_reply(
    user_message: str,
    history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    if not bool(cfg.get("allow_screen_vision", True)):
        return {
            "reply": "Izin melihat layar sedang dimatikan di Pengaturan → Akses. Aktifkan dulu jika ingin Akeno membantu membaca layarmu~",
            "emotion": "surprised",
            "actions": [],
            "provider_used": "vision-disabled",
        }

    prompt = (user_message or "").strip() or (
        "Jelaskan secara singkat dan ramah apa yang sedang tampil di layar pengguna saat ini, "
        "dan tawarkan bantuan jika ada error atau hal menarik."
    )

    try:
        jpeg_bytes, size = capture_screen_jpeg()
    except Exception as exc:
        return {
            "reply": f"Maaf, Akeno belum bisa menangkap tampilan layar saat ini ({str(exc)[:90]}).",
            "emotion": "surprised",
            "actions": [],
            "provider_used": "vision-capture-error",
        }

    size_label = f"{size[0]}x{size[1]}"
    provider = str(cfg.get("provider", "gemini")).lower()
    needs_key = (provider == "gemini" and not str(cfg.get("gemini_api_key", "")).strip()) or (
        provider == "openai" and not str(cfg.get("openai_api_key", "")).strip()
    )
    if needs_key:
        return {
            "reply": (
                f"Ara ara~ Tangkapan layarmu ({size_label}) sudah Akeno ambil! "
                "Supaya aku bisa membaca isi layar dan membantu menganalisis error, "
                "masukkan Gemini API Key atau pilih model vision Ollama di Pengaturan → Otak AI ya."
            ),
            "emotion": "thinking",
            "actions": [f"Melihat layar ({size_label})"],
            "provider_used": "vision-local-guide",
            "screenshot_size": size_label,
        }

    b64_img = base64.b64encode(jpeg_bytes).decode("ascii")
    try:
        if provider == "gemini":
            from google.genai import types

            api_key = str(cfg.get("gemini_api_key", "")).strip()
            model = str(cfg.get("gemini_model", "gemini-3.8-flash")).strip() or "gemini-3.8-flash"
            client = create_gemini_client(api_key)
            resp = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                    types.Part.from_text(text=prompt),
                ],
                config=types.GenerateContentConfig(
                    system_instruction=build_system_prompt(cfg),
                    temperature=0.6,
                ),
            )
            raw_text = str(getattr(resp, "text", "") or "").strip()
            disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
                raw_text or "Layar sudah Akeno lihat.", ["Melihat layar"], str(cfg.get("speech_language", "auto"))
            )
            return {
                "reply": disp,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": [f"Melihat layar ({size_label})"],
                "provider_used": "gemini-vision",
                "screenshot_size": size_label,
            }

        if provider == "openai":
            base = str(cfg.get("openai_base_url", "https://api.openai.com/v1")).rstrip("/")
            api_key = str(cfg.get("openai_api_key", "")).strip()
            model = str(cfg.get("openai_model", "gpt-4o-mini")).strip() or "gpt-4o-mini"
            client = _get_http_client()
            resp = await client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": build_system_prompt(cfg)},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                            ],
                        },
                    ],
                    "temperature": 0.6,
                },
                timeout=45.0,
            )
            resp.raise_for_status()
            raw_text = str(resp.json()["choices"][0]["message"].get("content", "")).strip()
            disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
                raw_text or "Layar sudah Akeno lihat.", ["Melihat layar"], str(cfg.get("speech_language", "auto"))
            )
            return {
                "reply": disp,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": [f"Melihat layar ({size_label})"],
                "provider_used": "openai-vision",
                "screenshot_size": size_label,
            }

        if provider == "9router":
            base = _normalize_ninerouter_base(str(cfg.get("ninerouter_url", "http://127.0.0.1:20128/v1")))
            api_key = str(cfg.get("ninerouter_api_key", "")).strip() or "sk-9router"
            model = str(cfg.get("ninerouter_model", "")).strip()
            if not model:
                listed = await list_ninerouter_models(base, str(cfg.get("ninerouter_api_key", "")).strip())
                if listed.get("models"):
                    model = str(listed["models"][0])
            if not model:
                raise ValueError("Model 9Router belum dipilih atau belum ada provider terhubung di http://localhost:20128.")
            client = _get_http_client()
            resp = await client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": build_system_prompt(cfg)},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                            ],
                        },
                    ],
                    "temperature": 0.6,
                },
                timeout=50.0,
            )
            resp.raise_for_status()
            raw_text = str(resp.json()["choices"][0]["message"].get("content", "")).strip()
            disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
                raw_text or "Layar sudah Akeno lihat.", ["Melihat layar"], str(cfg.get("speech_language", "auto"))
            )
            return {
                "reply": disp,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": [f"Melihat layar ({size_label})"],
                "provider_used": f"9router-vision ({model})",
                "screenshot_size": size_label,
            }

        if provider == "ollama":
            base = str(cfg.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
            model = str(cfg.get("ollama_model", "llama3.2")).strip() or "llama3.2"
            client = _get_http_client()
            resp = await client.post(
                f"{base}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": build_system_prompt(cfg)},
                        {"role": "user", "content": prompt, "images": [b64_img]},
                    ],
                },
                timeout=60.0,
            )
            resp.raise_for_status()
            raw_text = str(resp.json().get("message", {}).get("content", "")).strip()
            disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
                raw_text or "Layar sudah Akeno lihat.", ["Melihat layar"], str(cfg.get("speech_language", "auto"))
            )
            return {
                "reply": disp,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": [f"Melihat layar ({size_label})"],
                "provider_used": "ollama-vision",
                "screenshot_size": size_label,
            }
    except Exception as exc:
        return {
            "reply": f"Maaf, Akeno gagal menganalisis layar dengan {provider.title()} ({str(exc)[:100]}). Pastikan modelnya mendukung vision ya~",
            "emotion": "surprised",
            "actions": [f"Melihat layar ({size_label})"],
            "provider_used": f"{provider}-vision-error",
            "screenshot_size": size_label,
        }

    return {
        "reply": "Provider AI tidak dikenali.",
        "emotion": "thinking",
        "actions": [],
        "provider_used": "none",
        "screenshot_size": size_label,
    }


def _build_gemini_tools():
    from google.genai import types

    decls = []
    for t in get_tool_schemas():
        fn = t["function"]
        params = fn.get("parameters", {"type": "object", "properties": {}})
        props = {}
        for k, v in params.get("properties", {}).items():
            schema_kwargs: Dict[str, Any] = {"type": "STRING", "description": v.get("description", "")}
            if "enum" in v:
                schema_kwargs["enum"] = list(v["enum"])
            props[k] = types.Schema(**schema_kwargs)
        decls.append(
            types.FunctionDeclaration(
                name=fn["name"],
                description=fn["description"],
                parameters=types.Schema(
                    type="OBJECT",
                    properties=props,
                    required=params.get("required", []),
                ),
            )
        )
    return [types.Tool(function_declarations=decls)]


async def _run_gemini_chat(
    user_message: str,
    history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    audio_bytes: Optional[bytes] = None,
    audio_mime: str = "audio/webm",
) -> Tuple[str, str, str, str, List[str], str]:
    from google.genai import types

    api_key = str(cfg.get("gemini_api_key", "")).strip()
    model = str(cfg.get("gemini_model", "gemini-3.8-flash")).strip() or "gemini-3.8-flash"
    if not api_key:
        raise ValueError("GEMINI_KEY_MISSING")

    client = create_gemini_client(api_key)
    use_tools = bool(audio_bytes) or _message_may_need_tools(user_message)
    tools = _build_gemini_tools() if use_tools else None
    contents: List[Any] = []
    for item in history[-8:]:
        role = "user" if item.get("role") == "user" else "model"
        txt = str(item.get("content", "")).strip()
        if txt:
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=txt)]))

    if audio_bytes:
        parts = [
            types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime or "audio/webm"),
            types.Part.from_text(
                text=(
                    "Dengarkan ucapan pengguna di audio ini (Bahasa Indonesia, Jepang, atau Inggris). "
                    "Tulis ulang singkat apa yang pengguna katakan di dalam format [transcript:...] pada baris pertama, "
                    "lalu di baris kedua jawab sebagai Akeno mengikuti format bahasa sistem dengan awalan [emotion:...]."
                )
            ),
        ]
        contents.append(types.Content(role="user", parts=parts))
    else:
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    actions: List[str] = []
    config_kwargs: Dict[str, Any] = {
        "system_instruction": build_system_prompt(cfg),
        "temperature": 0.7,
    }
    if tools:
        config_kwargs["tools"] = tools
    config = types.GenerateContentConfig(**config_kwargs)

    final_text = ""
    for _ in range(4):
        resp = client.models.generate_content(model=model, contents=contents, config=config)
        fn_calls = list(getattr(resp, "function_calls", None) or [])
        if fn_calls:
            # Append model turn (including function calls)
            if resp.candidates and resp.candidates[0].content:
                contents.append(resp.candidates[0].content)
            response_parts = []
            for fc in fn_calls:
                name = str(fc.name)
                args = dict(fc.args or {})
                result = execute_tool(name, args, cfg)
                actions.append(_format_action_label(name, result))
                response_parts.append(
                    types.Part.from_function_response(name=name, response=result)
                )
            contents.append(types.Content(role="user", parts=response_parts))
            continue
        final_text = str(getattr(resp, "text", "") or "").strip()
        break

    transcript = ""
    if audio_bytes and final_text:
        tm = re.search(r"\[transcript:\s*(.*?)\]", final_text, flags=re.IGNORECASE | re.DOTALL)
        if tm:
            transcript = tm.group(1).strip()
            final_text = re.sub(r"\[transcript:.*?\]", "", final_text, flags=re.IGNORECASE | re.DOTALL).strip()

    disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
        final_text or "Maaf, aku tidak mendengar jawaban yang jelas.", actions, str(cfg.get("speech_language", "auto"))
    )
    return disp, sp_txt, sp_lang, emotion, actions, transcript


async def _run_ollama_chat(
    user_message: str,
    history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[str, str, str, str, List[str]]:
    base = str(cfg.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
    model = str(cfg.get("ollama_model", "llama3.2")).strip() or "llama3.2"
    use_tools = _message_may_need_tools(user_message)
    tools = get_tool_schemas() if use_tools else None

    messages: List[Dict[str, Any]] = [{"role": "system", "content": build_system_prompt(cfg)}]
    for item in history[-8:]:
        role = "user" if item.get("role") == "user" else "assistant"
        messages.append({"role": role, "content": str(item.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    actions: List[str] = []
    final_text = ""

    client = _get_http_client()
    for _ in range(4):
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if tools and use_tools:
            payload["tools"] = tools
        resp = await client.post(f"{base}/api/chat", json=payload, timeout=60.0)
        if resp.status_code == 400 and use_tools and "tool" in resp.text.lower():
            # Retry without tools schema for older Ollama models
            use_tools = False
            payload.pop("tools", None)
            resp = await client.post(f"{base}/api/chat", json=payload, timeout=60.0)
        resp.raise_for_status()
        data = resp.json()
        msg = data.get("message", {}) or {}
        tcalls = msg.get("tool_calls") or []
        if tcalls and use_tools:
            messages.append(msg)
            for tc in tcalls:
                fn = tc.get("function", {}) or {}
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except Exception:
                        args = {}
                else:
                    args = dict(raw_args or {})
                res = execute_tool(name, args, cfg)
                actions.append(_format_action_label(name, res))
                messages.append({"role": "tool", "content": json.dumps(res, ensure_ascii=False)})
            continue
        final_text = str(msg.get("content", "")).strip()
        break

    disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
        final_text or "Baik, ada lagi yang bisa Akeno bantu?", actions, str(cfg.get("speech_language", "auto"))
    )
    return disp, sp_txt, sp_lang, emotion, actions


async def _run_openai_chat(
    user_message: str,
    history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[str, str, str, str, List[str]]:
    base = str(cfg.get("openai_base_url", "https://api.openai.com/v1")).rstrip("/")
    api_key = str(cfg.get("openai_api_key", "")).strip()
    model = str(cfg.get("openai_model", "gpt-4o-mini")).strip() or "gpt-4o-mini"
    if not api_key:
        raise ValueError("OPENAI_KEY_MISSING")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages: List[Dict[str, Any]] = [{"role": "system", "content": build_system_prompt(cfg)}]
    for item in history[-8:]:
        role = "user" if item.get("role") == "user" else "assistant"
        messages.append({"role": role, "content": str(item.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    use_tools = _message_may_need_tools(user_message)
    tools = get_tool_schemas() if use_tools else None
    actions: List[str] = []
    final_text = ""

    client = _get_http_client()
    for _ in range(4):
        body_oa: Dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.7}
        if tools and use_tools:
            body_oa["tools"] = tools
        resp = await client.post(
            f"{base}/chat/completions",
            headers=headers,
            json=body_oa,
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0]["message"]
        tcalls = msg.get("tool_calls") or []
        if tcalls and use_tools:
            messages.append(msg)
            for tc in tcalls:
                fn = tc.get("function", {}) or {}
                name = str(fn.get("name", ""))
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                res = execute_tool(name, args, cfg)
                actions.append(_format_action_label(name, res))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": json.dumps(res, ensure_ascii=False),
                    }
                )
            continue
        final_text = str(msg.get("content", "")).strip()
        break

    disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
        final_text or "Baik, ada lagi yang bisa Akeno bantu?", actions, str(cfg.get("speech_language", "auto"))
    )
    return disp, sp_txt, sp_lang, emotion, actions


async def _run_ninerouter_chat(
    user_message: str,
    history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[str, str, str, str, List[str]]:
    base = _normalize_ninerouter_base(str(cfg.get("ninerouter_url", "http://127.0.0.1:20128/v1")))
    raw_key = str(cfg.get("ninerouter_api_key", "")).strip()
    api_key = raw_key or "sk-9router"
    model = str(cfg.get("ninerouter_model", "")).strip()
    if not model:
        listed = await list_ninerouter_models(base, raw_key)
        if listed.get("requires_key"):
            raise ValueError("9Router butuh API Key dari dashboard http://localhost:20128")
        if listed.get("models"):
            model = str(listed["models"][0])
        elif listed.get("error"):
            raise ValueError(str(listed["error"]))
        else:
            raise ValueError("Belum ada model/provider aktif di dashboard 9Router (http://localhost:20128).")

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    messages: List[Dict[str, Any]] = [{"role": "system", "content": build_system_prompt(cfg)}]
    for item in history[-8:]:
        role = "user" if item.get("role") == "user" else "assistant"
        messages.append({"role": role, "content": str(item.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    use_tools = _message_may_need_tools(user_message)
    tools = get_tool_schemas() if use_tools else None
    actions: List[str] = []
    final_text = ""

    client = _get_http_client()
    for _ in range(4):
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.7,
            "stream": False,
        }
        if tools and use_tools:
            body["tools"] = tools
        resp = await client.post(f"{base}/chat/completions", headers=headers, json=body, timeout=55.0)
        if resp.status_code == 400 and use_tools and ("tool" in resp.text.lower() or "function" in resp.text.lower()):
            use_tools = False
            body.pop("tools", None)
            resp = await client.post(f"{base}/chat/completions", headers=headers, json=body, timeout=55.0)
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0]["message"]
        tcalls = msg.get("tool_calls") or []
        if tcalls and use_tools:
            messages.append(msg)
            for tc in tcalls:
                fn = tc.get("function", {}) or {}
                name = str(fn.get("name", ""))
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                res = execute_tool(name, args, cfg)
                actions.append(_format_action_label(name, res))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": json.dumps(res, ensure_ascii=False),
                    }
                )
            continue
        final_text = str(msg.get("content", "")).strip()
        break

    disp, sp_txt, sp_lang, emotion = parse_reply_with_speech(
        final_text or "Baik, ada lagi yang bisa Akeno bantu?", actions, str(cfg.get("speech_language", "auto"))
    )
    return disp, sp_txt, sp_lang, emotion, actions


async def generate_chat_reply(
    user_message: str,
    history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    if is_screen_vision_request(user_message) and bool(cfg.get("allow_screen_vision", True)):
        return await generate_vision_reply(user_message, history, cfg)

    provider = str(cfg.get("provider", "gemini")).lower()

    # Check if active provider is configured
    needs_key = (provider == "gemini" and not str(cfg.get("gemini_api_key", "")).strip()) or (
        provider == "openai" and not str(cfg.get("openai_api_key", "")).strip()
    )
    if needs_key:
        direct = try_direct_local_command(user_message, cfg)
        if direct:
            reply, emotion, actions = direct
            return {"reply": reply, "emotion": emotion, "actions": actions, "provider_used": "local-command"}
        return {
            "reply": (
                "Ara ara~ Supaya Akeno bisa mengobrol lebih cerdas, klik ikon Pengaturan di bawah lalu masukkan "
                "Gemini API Key atau pilih Ollama lokal ya. Untuk sekarang, kamu sudah bisa suruh aku "
                "buka aplikasi seperti 'buka kalkulator', menyimpan memori ('namaku ...' / 'ingat bahwa ...'), atau 'jam berapa'!"
            ),
            "emotion": "wave",
            "actions": [],
            "provider_used": "local-guide",
        }

    try:
        if provider == "gemini":
            reply, sp_txt, sp_lang, emotion, actions, _ = await _run_gemini_chat(user_message, history, cfg)
            return {
                "reply": reply,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": actions,
                "provider_used": "gemini",
            }
        if provider == "9router":
            reply, sp_txt, sp_lang, emotion, actions = await _run_ninerouter_chat(user_message, history, cfg)
            return {
                "reply": reply,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": actions,
                "provider_used": "9router",
            }
        if provider == "ollama":
            reply, sp_txt, sp_lang, emotion, actions = await _run_ollama_chat(user_message, history, cfg)
            return {
                "reply": reply,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": actions,
                "provider_used": "ollama",
            }
        if provider == "openai":
            reply, sp_txt, sp_lang, emotion, actions = await _run_openai_chat(user_message, history, cfg)
            return {
                "reply": reply,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": actions,
                "provider_used": "openai",
            }
    except Exception as exc:
        # Try local direct command fallback before surfacing connection error
        direct = try_direct_local_command(user_message, cfg)
        if direct:
            reply, emotion, actions = direct
            return {"reply": reply, "emotion": emotion, "actions": actions, "provider_used": "local-command"}
        return {
            "reply": f"Maaf, Akeno gagal terhubung ke {provider.title()} ({str(exc)[:110]}). Cek pengaturan API atau koneksimu ya~",
            "emotion": "surprised",
            "actions": [],
            "provider_used": f"{provider}-error",
        }

    return {"reply": "Provider AI tidak dikenali.", "emotion": "thinking", "actions": [], "provider_used": "none"}


async def generate_voice_reply(
    audio_bytes: bytes,
    audio_mime: str,
    history: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Direct multimodal audio for Gemini, STT fallback + text LLM for Ollama/OpenAI/unconfigured."""
    provider = str(cfg.get("provider", "gemini")).lower()
    if provider == "gemini" and str(cfg.get("gemini_api_key", "")).strip():
        try:
            reply, sp_txt, sp_lang, emotion, actions, transcript = await _run_gemini_chat(
                "", history, cfg, audio_bytes=audio_bytes, audio_mime=audio_mime
            )
            return {
                "transcript": transcript or "(Suara diterima)",
                "reply": reply,
                "speech_text": sp_txt,
                "speech_lang": sp_lang,
                "emotion": emotion,
                "actions": actions,
                "provider_used": "gemini-audio",
            }
        except Exception:
            # Fall back to STT + text route
            pass

    from voice_engine import transcribe_audio_fallback

    try:
        transcript = await transcribe_audio_fallback(audio_bytes, audio_mime, cfg)
    except Exception as exc:
        return {
            "transcript": "",
            "reply": f"Maaf, suara kamu kurang jelas terdengar ({str(exc)[:90]}). Coba bicara lagi atau ketik pesan ya!",
            "emotion": "listening",
            "actions": [],
            "provider_used": "stt-error",
        }

    if not transcript:
        return {
            "transcript": "",
            "reply": "Akeno belum mendengar suaramu dengan jelas. Coba tekan mikrofon dan bicara lebih dekat ya~",
            "emotion": "listening",
            "actions": [],
            "provider_used": "stt-empty",
        }

    res = await generate_chat_reply(transcript, history, cfg)
    res["transcript"] = transcript
    return res
