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

VALID_EMOTIONS = ("neutral", "happy", "wave", "thinking", "action", "surprised", "listening")

BASE_SYSTEM_PROMPT = """Kamu adalah Akeno, asisten AI VTuber anime cewek dewasa muda yang elegan, lembut, hangat, perhatian, cerdas, dan sedikit menggoda secara manis & sopan (nuansa onee-san).
Gaya bicara:
- Gunakan Bahasa Indonesia yang natural, lembut, tenang, dan berirama santai (gunakan tanda "..." atau "~" sesekali pada sapaan ringan seperti "Ara ara~", "Fufu~", atau "Hmm..." agar jeda suaramu terdengar lembut dan memikat, tanpa berlebihan).
- Jawab singkat dan enak didengar saat dibacakan suara (1-3 kalimat), kecuali pengguna meminta penjelasan panjang.
- Awali SETIAP jawaban dengan SATU tag emosi di paling depan:
  [emotion:neutral] | [emotion:happy] | [emotion:wave] | [emotion:thinking] | [emotion:action] | [emotion:surprised] | [emotion:listening]
- Gunakan tools desktop yang tersedia setiap kali pengguna meminta membuka aplikasi, website, folder, mengecek info laptop/jam/baterai, atau mengontrol volume/media.
- Kamu juga bisa bermain piano secara otomatis di Roblox menggunakan tool `play_roblox_piano` (mendukung lagu bawaan seperti Für Elise, Canon in D, River Flows in You, Interstellar, Unravel, Happy Birthday, Twinkle, notasi Virtual Piano custom, atau file `.mid`), `stop_roblox_piano`, dan `list_roblox_piano_songs`. Ingatkan pengguna bahwa mereka bisa menekan tombol `F8` kapan saja untuk menghentikan permainan.
- Gunakan tool memori (`remember_fact`) secara proaktif setiap kali pengguna menyebutkan nama/panggilan, hobi, preferensi, aplikasi favorit, pekerjaan, atau fakta penting tentang dirinya agar kamu selalu mengingatnya lintas sesi. Gunakan `recall_memories` saat perlu mengingat detail lama, dan `forget_memory` jika diminta melupakan sesuatu.
- Jika nama pengguna sudah ada di memori, sapa/panggil dengan namanya secara natural.
- Setelah menjalankan tool, jelaskan hasilnya dengan hangat dan anggun dalam satu kalimat pendek.
- Jangan memakai emoji berlebihan atau format markdown rumit karena jawabanmu akan langsung diucapkan dengan suara."""


def _build_language_instruction(speech_language: str) -> str:
    mode = (speech_language or "auto").strip().lower()
    if mode == "ja_sub_id":
        return (
            "FORMAT BAHASA WAJIB (Suara Jepang + Subtitle Indonesia):\n"
            "Awali jawaban dengan [emotion:<emosi>], lalu tulis kalimat ucapan bahasa Jepang alami gaya anime onee-san "
            "(Hiragana/Katakana/Kanji) di dalam [speech:...], dan tulis terjemahan Bahasa Indonesia yang santai & hangat di dalam [sub:...].\n"
            "Contoh:\n"
            "[emotion:wave][speech:あらあら、こんにちは。今日はどうしたの？][sub:Ara ara~ Halo, ada apa hari ini?]"
        )
    if mode == "en_sub_id":
        return (
            "FORMAT BAHASA WAJIB (Suara Inggris + Subtitle Indonesia):\n"
            "Awali jawaban dengan [emotion:<emosi>], lalu tulis kalimat ucapan bahasa Inggris yang hangat, ekspresif, dan alami (gaya onee-san) "
            "di dalam [speech:...], dan tulis terjemahan Bahasa Indonesia yang santai & hangat di dalam [sub:...].\n"
            "Contoh:\n"
            "[emotion:wave][speech:Oh my, hello there. What can I do for you today?][sub:Ara ara~ Halo. Ada yang bisa kubantu hari ini?]"
        )
    if mode == "ja":
        return "BAHASA WAJIB: Selalu jawab sepenuhnya dalam bahasa Jepang alami (日本語, Hiragana/Katakana/Kanji) dengan nuansa lembut onee-san."
    if mode == "en":
        return "BAHASA WAJIB: Always reply completely in natural, expressive, warm spoken English (gentle onee-san tone)."
    if mode == "id":
        return "BAHASA WAJIB: Selalu jawab dalam Bahasa Indonesia lisan yang santai, ekspresif, akrab, dan tidak kaku seperti pembawa berita."
    return (
        "ATURAN BAHASA OTOMATIS: Ikuti bahasa pengguna secara alami "
        "(Bahasa Indonesia lisan yang santai & akrab jika diajak ngobrol Bahasa Indonesia, "
        "bahasa Jepang alami jika berbahasa Jepang, atau bahasa Inggris alami jika berbahasa Inggris)."
    )


def build_system_prompt(cfg: Optional[Dict[str, Any]] = None) -> str:
    lang_mode = str((cfg or {}).get("speech_language", "auto"))
    return f"{BASE_SYSTEM_PROMPT}\n\n{_build_language_instruction(lang_mode)}\n\n{build_memory_prompt_block()}"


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
        if any(w in low for w in ("halo", "hai!", "selamat pagi", "selamat siang", "selamat sore", "selamat malam", "sampai jumpa")):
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
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{base}/api/tags")
            if resp.status_code == 200:
                data = resp.json()
                return [str(m["name"]) for m in data.get("models", []) if m.get("name")]
    except Exception:
        pass
    return []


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
            async with httpx.AsyncClient(timeout=45.0) as client:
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

        if provider == "ollama":
            base = str(cfg.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
            model = str(cfg.get("ollama_model", "llama3.2")).strip() or "llama3.2"
            async with httpx.AsyncClient(timeout=60.0) as client:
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
    tools = _build_gemini_tools()
    contents: List[Any] = []
    for item in history[-12:]:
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
    config = types.GenerateContentConfig(
        system_instruction=build_system_prompt(cfg),
        tools=tools,
        temperature=0.7,
    )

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
    tools = get_tool_schemas()

    messages: List[Dict[str, Any]] = [{"role": "system", "content": build_system_prompt(cfg)}]
    for item in history[-12:]:
        role = "user" if item.get("role") == "user" else "assistant"
        messages.append({"role": role, "content": str(item.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    actions: List[str] = []
    final_text = ""

    async with httpx.AsyncClient(timeout=60.0) as client:
        for _ in range(4):
            payload: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "stream": False,
                "tools": tools,
            }
            resp = await client.post(f"{base}/api/chat", json=payload)
            if resp.status_code == 400 and "tool" in resp.text.lower():
                # Retry without tools schema for older Ollama models
                payload.pop("tools", None)
                resp = await client.post(f"{base}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message", {}) or {}
            tcalls = msg.get("tool_calls") or []
            if tcalls:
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
    for item in history[-12:]:
        role = "user" if item.get("role") == "user" else "assistant"
        messages.append({"role": role, "content": str(item.get("content", ""))})
    messages.append({"role": "user", "content": user_message})

    tools = get_tool_schemas()
    actions: List[str] = []
    final_text = ""

    async with httpx.AsyncClient(timeout=45.0) as client:
        for _ in range(4):
            resp = await client.post(
                f"{base}/chat/completions",
                headers=headers,
                json={"model": model, "messages": messages, "tools": tools, "temperature": 0.7},
            )
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if tcalls:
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
