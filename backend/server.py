"""FastAPI backend server for Akeno VTuber Desktop AI Assistant."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config_manager import (
    append_history,
    clear_history,
    get_public_config,
    load_config,
    load_history,
    save_config,
)
from desktop_tools import discover_windows_apps, run_terminal_command
from llm_engine import (
    close_http_clients,
    generate_chat_reply,
    generate_vision_reply,
    generate_voice_reply,
    list_gemini_models,
    list_ninerouter_models,
    list_ollama_models,
)
from long_term_memory import (
    clear_long_term_memory,
    forget_memory,
    load_memory,
    remember_fact,
    update_profile,
)
from voice_engine import (
    close_tts_http_clients,
    detect_wake_word,
    list_ninerouter_tts_models,
    load_voice_profile,
    synthesize_speech,
    transcribe_audio_fast,
)
from telegram_bridge import TelegramBridge

ROOT = Path(__file__).resolve().parent.parent
SPRITES_DIR = ROOT / "assets" / "sprites"
RENDERER_DIR = ROOT / "desktop" / "renderer"

app = FastAPI(title="Akeno VTuber AI Assistant API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if SPRITES_DIR.exists():
    app.mount("/sprites", StaticFiles(directory=str(SPRITES_DIR)), name="sprites")


class ChatRequest(BaseModel):
    message: str
    defer_tts: bool = False


class VisionRequest(BaseModel):
    message: str = ""
    defer_tts: bool = False


class TTSRequest(BaseModel):
    text: str
    voice: str = ""
    rate: str = ""
    pitch: str = ""
    emotion: str = "neutral"
    style_enabled: bool | None = None
    style_preset: str = ""
    rvc_enabled: bool | None = None
    rvc_pitch_shift: int | None = None
    rvc_index_rate: float | None = None
    speech_lang: str | None = None
    personality_mode: str = ""
    tts_provider: str = ""
    ninerouter_tts_model: str = ""


class LearnVoiceRequest(BaseModel):
    source: str


class PianoPlayRequest(BaseModel):
    song: str = ""
    sheet: str = ""
    midi_path: str = ""
    bpm: int = 120
    speed: float = 1.0
    countdown: float = 2.5
    auto_focus: bool = True


class TerminalRunRequest(BaseModel):
    command: str
    shell: str = "powershell"
    cwd: str = ""
    timeout_sec: int = 30
    visible: bool = False


_desktop_event_queues: set[asyncio.Queue[str]] = set()
_rvc_idle_watchdog_task: asyncio.Task | None = None


async def broadcast_desktop_event(event_type: str, payload: Dict[str, Any]) -> None:
    msg = f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
    dead: list[asyncio.Queue[str]] = []
    for q in list(_desktop_event_queues):
        try:
            q.put_nowait(msg)
        except Exception:
            dead.append(q)
    for q in dead:
        _desktop_event_queues.discard(q)


telegram_bridge = TelegramBridge(
    broadcast_event=broadcast_desktop_event,
    tts_fn=lambda text, cfg, emotion="neutral", speech_lang="auto": _maybe_tts(
        text, cfg, emotion=emotion, speech_lang=speech_lang
    ),
    get_desktop_client_count=lambda: len(_desktop_event_queues),
)


async def _prewarm_rvc_background(model_name: str) -> None:
    try:
        from rvc_engine import get_rvc_converter

        conv = get_rvc_converter(model_name or "akeno")
        elapsed = await asyncio.to_thread(conv.prewarm)
        print(f"[RVC_PREWARM] Ready ({conv.device}) in {elapsed:.2f}s", file=sys.stderr, flush=True)
    except Exception as exc:
        print(f"[RVC_PREWARM_SKIP] {type(exc).__name__}: {str(exc)[:160]}", file=sys.stderr, flush=True)


async def _rvc_idle_watchdog() -> None:
    try:
        while True:
            await asyncio.sleep(30.0)
            if "rvc_engine" not in sys.modules:
                continue
            try:
                idle_sec = int(load_config().get("rvc_idle_unload_sec", 180) or 0)
                if idle_sec > 0:
                    from rvc_engine import unload_rvc_if_idle

                    unloaded = await asyncio.to_thread(unload_rvc_if_idle, idle_sec)
                    if unloaded:
                        print(f"[RVC_IDLE_UNLOAD] Freed RAM/VRAM after {idle_sec}s idle", file=sys.stderr, flush=True)
            except Exception:
                pass
    except asyncio.CancelledError:
        pass


@app.on_event("startup")
async def _on_startup() -> None:
    global _rvc_idle_watchdog_task
    await telegram_bridge.sync_with_config()
    cfg = load_config()
    if (
        bool(cfg.get("tts_enabled", True))
        and bool(cfg.get("rvc_enabled", True))
        and bool(cfg.get("rvc_prewarm_on_startup", False))
    ):
        asyncio.create_task(_prewarm_rvc_background(str(cfg.get("rvc_model_name", "akeno"))))
    _rvc_idle_watchdog_task = asyncio.create_task(_rvc_idle_watchdog())


@app.on_event("shutdown")
async def _on_shutdown() -> None:
    global _rvc_idle_watchdog_task
    if _rvc_idle_watchdog_task is not None:
        _rvc_idle_watchdog_task.cancel()
        try:
            await _rvc_idle_watchdog_task
        except asyncio.CancelledError:
            pass
        _rvc_idle_watchdog_task = None
    await telegram_bridge.stop()
    await close_http_clients()
    await close_tts_http_clients()


@app.get("/api/events")
async def api_events() -> StreamingResponse:
    q: asyncio.Queue[str] = asyncio.Queue(maxsize=32)
    _desktop_event_queues.add(q)

    async def event_stream():
        try:
            yield "event: connected\ndata: {\"ok\": true}\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield item
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            _desktop_event_queues.discard(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    cfg = load_config()
    return {
        "ok": True,
        "assistant": cfg.get("assistant_name", "Akeno"),
        "provider": cfg.get("provider", "gemini"),
        "tts_enabled": bool(cfg.get("tts_enabled", True)),
        "sprites_available": (SPRITES_DIR / "sprites.json").exists(),
        "telegram_connected": bool(telegram_bridge.connected),
    }


@app.get("/api/config")
async def api_get_config() -> Dict[str, Any]:
    return get_public_config()


@app.post("/api/config")
async def api_save_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    saved = save_config(payload)
    await telegram_bridge.sync_with_config()
    return saved


@app.get("/api/telegram/status")
async def api_telegram_status() -> Dict[str, Any]:
    return {"ok": True, **telegram_bridge.status()}


@app.post("/api/telegram/test")
async def api_telegram_test(payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    typed_token = str((payload or {}).get("token", "") or "").strip()
    return await telegram_bridge.send_test_ping(typed_token)


@app.post("/api/telegram/pairing-code")
async def api_telegram_pairing_code() -> Dict[str, Any]:
    return {"ok": True, "pairing_code": telegram_bridge.regenerate_pairing_code()}


@app.get("/api/ollama/models")
async def api_ollama_models(url: str = "") -> Dict[str, Any]:
    cfg = load_config()
    target = url or str(cfg.get("ollama_url", "http://127.0.0.1:11434"))
    models = await list_ollama_models(target)
    return {"ok": True, "url": target, "models": models}


@app.post("/api/gemini/models")
async def api_gemini_models(payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = load_config()
    provided_key = str((payload or {}).get("api_key", "") or "").strip()
    key = provided_key or str(cfg.get("gemini_api_key", "") or "").strip()
    return await list_gemini_models(key)


@app.post("/api/ninerouter/models")
async def api_ninerouter_models(payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = load_config()
    body = payload or {}
    target_url = str(body.get("url", "") or cfg.get("ninerouter_url", "http://127.0.0.1:20128/v1")).strip()
    provided_key = str(body.get("api_key", "") or "").strip()
    key = provided_key or str(cfg.get("ninerouter_api_key", "") or "").strip()
    return await list_ninerouter_models(target_url, key)


@app.post("/api/ninerouter/tts-models")
async def api_ninerouter_tts_models(payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = load_config()
    body = payload or {}
    target_url = str(body.get("url", "") or cfg.get("ninerouter_url", "http://127.0.0.1:20128/v1")).strip()
    provided_key = str(body.get("api_key", "") or "").strip()
    key = provided_key or str(cfg.get("ninerouter_api_key", "") or "").strip()
    return await list_ninerouter_tts_models(target_url, key)


@app.post("/api/ninerouter/start")
async def api_ninerouter_start() -> Dict[str, Any]:
    import shutil
    import subprocess

    cfg = load_config()
    base_url = str(cfg.get("ninerouter_url", "http://127.0.0.1:20128/v1"))
    key = str(cfg.get("ninerouter_api_key", "") or "").strip()

    check = await list_ninerouter_models(base_url, key)
    if check.get("running"):
        return {**check, "dashboard_url": "http://localhost:20128", "already_running": True}

    exe = shutil.which("9router.cmd") or shutil.which("9router")
    if not exe:
        return {
            "ok": False,
            "running": False,
            "dashboard_url": "http://localhost:20128",
            "error": "Perintah 9router tidak ditemukan. Jalankan `npm install -g 9router` terlebih dahulu.",
        }

    try:
        subprocess.Popen(
            [exe, "--host", "127.0.0.1", "--no-browser", "--skip-update"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    except Exception as exc:
        return {
            "ok": False,
            "running": False,
            "dashboard_url": "http://localhost:20128",
            "error": f"Gagal menyalakan 9Router: {str(exc)[:120]}",
        }

    for _ in range(16):
        await asyncio.sleep(0.5)
        check = await list_ninerouter_models(base_url, key)
        if check.get("running"):
            return {**check, "dashboard_url": "http://localhost:20128", "started": True}

    return {
        "ok": False,
        "running": False,
        "dashboard_url": "http://localhost:20128",
        "error": "9Router sedang starting atau membutuhkan waktu lebih lama. Cek http://localhost:20128 sebentar lagi.",
    }


@app.get("/api/apps")
async def api_list_apps(q: str = "") -> Dict[str, Any]:
    apps = discover_windows_apps(force=False)
    query = q.strip().lower()
    filtered = [a for a in apps if (not query or query in a["name"].lower())]
    return {"ok": True, "count": len(filtered), "total": len(apps), "apps": filtered}


@app.post("/api/apps/rescan")
async def api_rescan_apps() -> Dict[str, Any]:
    apps = discover_windows_apps(force=True)
    return {"ok": True, "count": len(apps), "apps": apps}


@app.get("/api/sprites")
async def api_sprites() -> Dict[str, Any]:
    manifest_path = SPRITES_DIR / "sprites.json"
    if not manifest_path.exists():
        return {"character": "Akeno", "canvas_size": 768, "default_pose": "idle_closed", "poses": []}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@app.get("/api/memories")
async def api_get_memories() -> Dict[str, Any]:
    data = load_memory()
    facts = list(data.get("facts", []))
    facts.sort(key=lambda f: str(f.get("updated_at", "")), reverse=True)
    return {"ok": True, "profile": data.get("profile", {}), "facts": facts}


@app.post("/api/memories")
async def api_add_memory(payload: Dict[str, Any]) -> Dict[str, Any]:
    has_profile_update = any(k in payload for k in ("user_name", "nickname", "notes"))
    content = str(payload.get("content", "") or "").strip()
    category = str(payload.get("category", "catatan") or "catatan")
    if has_profile_update and not content:
        res = update_profile(
            user_name=str(payload["user_name"]) if "user_name" in payload else None,
            nickname=str(payload["nickname"]) if "nickname" in payload else None,
            notes=str(payload["notes"]) if "notes" in payload else None,
        )
        return res
    res = remember_fact(
        content=content,
        category=category,
        user_name=str(payload.get("user_name", "") or ""),
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Gagal menyimpan memori."))
    return res


@app.delete("/api/memories/{mem_id}")
async def api_delete_memory(mem_id: str) -> Dict[str, Any]:
    res = forget_memory(mem_id)
    if not res.get("ok"):
        raise HTTPException(status_code=404, detail=res.get("error", "Memori tidak ditemukan."))
    return res


@app.delete("/api/memories")
async def api_clear_memories() -> Dict[str, Any]:
    clear_long_term_memory()
    return {"ok": True}


@app.get("/api/history")
async def api_get_history() -> Dict[str, Any]:
    return {"ok": True, "history": load_history()}


@app.delete("/api/history")
async def api_clear_history() -> Dict[str, Any]:
    clear_history()
    return {"ok": True}


async def _maybe_tts(
    text: str,
    cfg: Dict[str, Any],
    emotion: str = "neutral",
    speech_lang: str = "auto",
) -> str:
    if not cfg.get("tts_enabled", True):
        return ""
    try:
        return await synthesize_speech(
            text=text,
            voice=str(cfg.get("tts_voice", "en-US-EmmaMultilingualNeural")),
            rate=str(cfg.get("tts_rate", "+0%")),
            pitch=str(cfg.get("tts_pitch", "-2Hz")),
            emotion=emotion,
            style_enabled=bool(cfg.get("tts_style_enabled", True)),
            style_preset=str(cfg.get("tts_style_preset", "akeno_learned")),
            rvc_enabled=bool(cfg.get("rvc_enabled", True)),
            rvc_model_name=str(cfg.get("rvc_model_name", "akeno")),
            rvc_pitch_shift=int(cfg.get("rvc_pitch_shift", 0)),
            rvc_index_rate=float(cfg.get("rvc_index_rate", 0.20)),
            speech_lang=speech_lang or "auto",
            personality_mode=str(cfg.get("personality_mode", "onee_san")),
            tts_provider=str(cfg.get("tts_provider", "edge")),
            ninerouter_url=str(cfg.get("ninerouter_url", "http://127.0.0.1:20128/v1")),
            ninerouter_api_key=str(cfg.get("ninerouter_api_key", "")),
            ninerouter_tts_model=str(cfg.get("ninerouter_tts_model", "gemini/gemini-3.1-flash-tts-preview")),
        )
    except Exception as exc:
        print(f"[TTS_ERROR] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return ""


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> Dict[str, Any]:
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")
    cfg = load_config()
    history = load_history()

    result = await generate_chat_reply(message, history, cfg)
    reply = result["reply"]
    speech_text = str(result.get("speech_text") or reply)
    speech_lang = str(result.get("speech_lang") or "auto")
    emotion = result["emotion"]
    actions = result.get("actions", [])

    append_history("user", message, "neutral")
    append_history("assistant", reply, emotion, actions)

    wants_tts = bool(cfg.get("tts_enabled", True)) and bool(speech_text.strip())
    if req.defer_tts or not wants_tts:
        audio_b64 = ""
        tts_pending = bool(req.defer_tts and wants_tts)
    else:
        audio_b64 = await _maybe_tts(speech_text, cfg, emotion=emotion, speech_lang=speech_lang)
        tts_pending = False
    return {
        "reply": reply,
        "speech_text": speech_text,
        "speech_lang": speech_lang,
        "emotion": emotion,
        "actions": actions,
        "audio_base64": audio_b64,
        "tts_pending": tts_pending,
        "provider_used": result.get("provider_used", ""),
    }


@app.post("/api/voice-chat")
async def api_voice_chat(
    audio: UploadFile = File(...),
    defer_tts: bool = Form(False),
) -> Dict[str, Any]:
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="File audio kosong.")
    cfg = load_config()
    history = load_history()
    mime = audio.content_type or "audio/webm"

    result = await generate_voice_reply(audio_bytes, mime, history, cfg)
    transcript = result.get("transcript", "").strip()
    reply = result["reply"]
    speech_text = str(result.get("speech_text") or reply)
    speech_lang = str(result.get("speech_lang") or "auto")
    emotion = result["emotion"]
    actions = result.get("actions", [])

    if transcript:
        append_history("user", transcript, "neutral")
        append_history("assistant", reply, emotion, actions)

    wants_tts = bool(cfg.get("tts_enabled", True)) and bool(speech_text.strip())
    if defer_tts or not wants_tts:
        audio_b64 = ""
        tts_pending = bool(defer_tts and wants_tts)
    else:
        audio_b64 = await _maybe_tts(speech_text, cfg, emotion=emotion, speech_lang=speech_lang)
        tts_pending = False
    return {
        "transcript": transcript,
        "reply": reply,
        "speech_text": speech_text,
        "speech_lang": speech_lang,
        "emotion": emotion,
        "actions": actions,
        "audio_base64": audio_b64,
        "tts_pending": tts_pending,
        "provider_used": result.get("provider_used", ""),
    }


@app.post("/api/vision-chat")
async def api_vision_chat(req: VisionRequest) -> Dict[str, Any]:
    cfg = load_config()
    history = load_history()
    user_msg = req.message.strip() or "Lihat dan jelaskan singkat isi layarku."

    result = await generate_vision_reply(req.message.strip(), history, cfg)
    reply = result["reply"]
    speech_text = str(result.get("speech_text") or reply)
    speech_lang = str(result.get("speech_lang") or "auto")
    emotion = result["emotion"]
    actions = result.get("actions", [])

    append_history("user", f"[Layar] {user_msg}", "neutral")
    append_history("assistant", reply, emotion, actions)

    wants_tts = bool(cfg.get("tts_enabled", True)) and bool(speech_text.strip())
    if req.defer_tts or not wants_tts:
        audio_b64 = ""
        tts_pending = bool(req.defer_tts and wants_tts)
    else:
        audio_b64 = await _maybe_tts(speech_text, cfg, emotion=emotion, speech_lang=speech_lang)
        tts_pending = False
    return {
        "reply": reply,
        "speech_text": speech_text,
        "speech_lang": speech_lang,
        "emotion": emotion,
        "actions": actions,
        "audio_base64": audio_b64,
        "tts_pending": tts_pending,
        "provider_used": result.get("provider_used", ""),
        "screenshot_size": result.get("screenshot_size", ""),
    }


@app.post("/api/wake-check")
async def api_wake_check(
    audio: UploadFile = File(...),
    active_followup: bool = Form(False),
) -> Dict[str, Any]:
    audio_bytes = await audio.read()
    if not audio_bytes or len(audio_bytes) < 400:
        return {"triggered": False, "transcript": ""}

    cfg = load_config()
    mime = audio.content_type or "audio/webm"
    transcript = await transcribe_audio_fast(audio_bytes, mime, cfg)
    if not transcript:
        return {"triggered": False, "transcript": ""}

    if active_followup:
        matched, command = True, transcript
    else:
        matched, command = detect_wake_word(transcript, str(cfg.get("wake_word_phrases", "")))

    if not matched:
        return {"triggered": False, "transcript": transcript}

    if not command:
        reply = "Ara ara~ Ya, ada apa? Akeno mendengarkan..."
        audio_b64 = await _maybe_tts(reply, cfg, emotion="listening")
        return {
            "triggered": True,
            "mode": "wake",
            "transcript": transcript,
            "command": "",
            "reply": reply,
            "emotion": "listening",
            "actions": ["Mode Siaga aktif"],
            "audio_base64": audio_b64,
            "provider_used": "wake-ack",
        }

    history = load_history()
    result = await generate_chat_reply(command, history, cfg)
    reply = result["reply"]
    speech_text = str(result.get("speech_text") or reply)
    speech_lang = str(result.get("speech_lang") or "auto")
    emotion = result["emotion"]
    actions = result.get("actions", [])

    append_history("user", command, "neutral")
    append_history("assistant", reply, emotion, actions)

    audio_b64 = await _maybe_tts(speech_text, cfg, emotion=emotion, speech_lang=speech_lang)
    return {
        "triggered": True,
        "mode": "command",
        "transcript": transcript,
        "command": command,
        "reply": reply,
        "speech_text": speech_text,
        "speech_lang": speech_lang,
        "emotion": emotion,
        "actions": actions,
        "audio_base64": audio_b64,
        "provider_used": result.get("provider_used", ""),
    }


@app.get("/api/voice-profile")
async def api_get_voice_profile() -> Dict[str, Any]:
    return {"ok": True, "profile": load_voice_profile()}


@app.post("/api/voice-profile/learn")
async def api_learn_voice_profile(req: LearnVoiceRequest) -> Dict[str, Any]:
    source = (req.source or "").strip()
    if not source:
        raise HTTPException(status_code=400, detail="Masukkan URL YouTube atau path file audio.")
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        from learn_voice_style import learn_from_source

        profile = await asyncio.to_thread(
            learn_from_source,
            source,
            source.lower().startswith(("http://", "https://")),
        )
        return {"ok": True, "profile": profile}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/rvc/status")
async def api_rvc_status() -> Dict[str, Any]:
    cfg = load_config()
    try:
        from rvc_engine import get_rvc_status

        st = get_rvc_status(str(cfg.get("rvc_model_name", "akeno")))
        st["idle_unload_sec"] = int(cfg.get("rvc_idle_unload_sec", 180) or 0)
        return st
    except Exception as exc:
        return {"ok": False, "loaded": False, "cuda_available": False, "last_error": str(exc)[:200]}


@app.post("/api/rvc/unload")
async def api_rvc_unload() -> Dict[str, Any]:
    from rvc_engine import unload_rvc_now

    return await asyncio.to_thread(unload_rvc_now)


@app.get("/api/piano/songs")
async def api_piano_songs() -> Dict[str, Any]:
    from roblox_piano import get_piano_player

    player = get_piano_player()
    songs = player.list_songs()
    return {"ok": True, "count": len(songs), "songs": songs}


@app.get("/api/piano/status")
async def api_piano_status() -> Dict[str, Any]:
    from roblox_piano import get_piano_player

    return {"ok": True, **get_piano_player().status()}


@app.post("/api/piano/play")
async def api_piano_play(req: PianoPlayRequest) -> Dict[str, Any]:
    cfg = load_config()
    if not bool(cfg.get("allow_system_control", True)):
        raise HTTPException(
            status_code=403,
            detail="Izin kontrol sistem/piano Roblox sedang dimatikan di Pengaturan → Akses.",
        )
    from roblox_piano import get_piano_player

    player = get_piano_player()
    if req.midi_path.strip():
        res = player.play_midi(
            req.midi_path.strip(),
            speed=req.speed,
            countdown=req.countdown,
            auto_focus=req.auto_focus,
        )
    elif req.sheet.strip():
        res = player.play_sheet(
            req.sheet.strip(),
            bpm=req.bpm,
            speed=req.speed,
            countdown=req.countdown,
            auto_focus=req.auto_focus,
        )
    else:
        res = player.play_song(
            req.song.strip() or "fur_elise",
            speed=req.speed,
            countdown=req.countdown,
            auto_focus=req.auto_focus,
        )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "Gagal memutar piano."))
    return res


@app.post("/api/piano/stop")
async def api_piano_stop() -> Dict[str, Any]:
    from roblox_piano import get_piano_player

    return get_piano_player().stop()


@app.post("/api/terminal/run")
async def api_terminal_run(req: TerminalRunRequest) -> Dict[str, Any]:
    cfg = load_config()
    if not bool(cfg.get("allow_terminal_access", True)):
        raise HTTPException(
            status_code=403,
            detail="Izin akses terminal sedang dimatikan di Pengaturan → Sistem.",
        )
    res = await asyncio.to_thread(
        run_terminal_command,
        req.command,
        shell=req.shell,
        cwd=req.cwd,
        timeout_sec=req.timeout_sec,
        visible=req.visible,
        allow_terminal_access=True,
    )
    return res


@app.post("/api/tts")
async def api_tts(req: TTSRequest) -> Dict[str, Any]:
    cfg = load_config()
    voice = req.voice or str(cfg.get("tts_voice", "en-US-EmmaMultilingualNeural"))
    rate = req.rate or str(cfg.get("tts_rate", "+0%"))
    pitch = req.pitch or str(cfg.get("tts_pitch", "-2Hz"))
    style_enabled = bool(cfg.get("tts_style_enabled", True)) if req.style_enabled is None else bool(req.style_enabled)
    style_preset = req.style_preset or str(cfg.get("tts_style_preset", "akeno_learned"))
    rvc_enabled = bool(cfg.get("rvc_enabled", True)) if req.rvc_enabled is None else bool(req.rvc_enabled)
    rvc_pitch_shift = int(cfg.get("rvc_pitch_shift", 0)) if req.rvc_pitch_shift is None else int(req.rvc_pitch_shift)
    rvc_index_rate = float(cfg.get("rvc_index_rate", 0.20)) if req.rvc_index_rate is None else float(req.rvc_index_rate)
    speech_lang = req.speech_lang or "auto"
    personality_mode = req.personality_mode or str(cfg.get("personality_mode", "onee_san"))
    tts_provider = req.tts_provider or str(cfg.get("tts_provider", "edge"))
    ninerouter_tts_model = req.ninerouter_tts_model or str(cfg.get("ninerouter_tts_model", "gemini/gemini-3.1-flash-tts-preview"))
    try:
        audio_b64 = await synthesize_speech(
            req.text,
            voice=voice,
            rate=rate,
            pitch=pitch,
            emotion=req.emotion or "neutral",
            style_enabled=style_enabled,
            style_preset=style_preset,
            rvc_enabled=rvc_enabled,
            rvc_model_name=str(cfg.get("rvc_model_name", "akeno")),
            rvc_pitch_shift=rvc_pitch_shift,
            rvc_index_rate=rvc_index_rate,
            speech_lang=speech_lang,
            personality_mode=personality_mode,
            tts_provider=tts_provider,
            ninerouter_url=str(cfg.get("ninerouter_url", "http://127.0.0.1:20128/v1")),
            ninerouter_api_key=str(cfg.get("ninerouter_api_key", "")),
            ninerouter_tts_model=ninerouter_tts_model,
        )
        return {"ok": True, "audio_base64": audio_b64}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# Convenient browser preview static serving of renderer files
if RENDERER_DIR.exists():
    @app.get("/")
    async def serve_index() -> FileResponse:
        return FileResponse(str(RENDERER_DIR / "index.html"))

    app.mount("/", StaticFiles(directory=str(RENDERER_DIR)), name="renderer")
