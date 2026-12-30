"""Owner-locked Telegram Remote Bridge for Akeno VTuber Assistant.

Uses pure httpx Telegram Bot API long polling (getUpdates) — zero webhooks,
zero port forwarding, zero extra dependencies. Every action, avatar animation,
and synthesized voice output runs right on this laptop.
"""
from __future__ import annotations

import asyncio
import base64
import datetime as dt
import os
import re
import secrets
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

import httpx

from config_manager import append_history, load_config, load_history, save_config
from desktop_tools import get_system_info, run_terminal_command
from llm_engine import (
    generate_chat_reply,
    generate_vision_reply,
    generate_voice_reply,
    is_screen_vision_request,
)
from vision_engine import capture_screen_jpeg

_SS_INTENT_RE = re.compile(
    r"(?:\bss\b|\bscreenshot\b|\bscreenshoot\b|\bscreen\s*shot\b|tangkap\s+layar|foto\s+layar|ambil\s+layar|kirim\s+(?:gambar\s+)?layar|capture\s+screen)",
    re.IGNORECASE,
)
_VISION_ASK_RE = re.compile(
    r"(?:jelaskan|baca|apa\s+itu|ada\s+apa|kenapa|error|analisis|cek\s+isi|explain|read|what)",
    re.IGNORECASE,
)


def _is_screenshot_request(text: str) -> bool:
    return bool(_SS_INTENT_RE.search(text or ""))

ROOT_DIR = Path(__file__).resolve().parent.parent
DESKTOP_DIR = ROOT_DIR / "desktop"

BroadcastFn = Callable[[str, Dict[str, Any]], Awaitable[None]]
TtsFn = Callable[[str, Dict[str, Any], str, str], Awaitable[str]]
ClientCountFn = Callable[[], int]


def _sanitize(msg: str, token: str = "") -> str:
    text = str(msg or "")
    if token and len(token) >= 6:
        text = text.replace(token, "***")
    # Also redact any Telegram bot token pattern just in case
    text = re.sub(r"\d{7,12}:[A-Za-z0-9_-]{30,}", "***", text)
    return text[:260]


def _parse_allowed_ids(csv_str: Any) -> Set[str]:
    if not csv_str:
        return set()
    tokens = re.split(r"[\s,;]+", str(csv_str).strip())
    return {t for t in tokens if t and re.fullmatch(r"-?\d+", t)}


def _mask_chat_ids(csv_str: Any) -> str:
    ids = sorted(_parse_allowed_ids(csv_str))
    if not ids:
        return ""
    masked = []
    for cid in ids:
        if len(cid) > 5:
            masked.append(f"{cid[:3]}...{cid[-2:]}")
        else:
            masked.append(cid)
    return ", ".join(masked)


def _split_chunks(text: str, limit: int = 3900) -> List[str]:
    raw = (text or "").strip()
    if not raw:
        return []
    if len(raw) <= limit:
        return [raw]
    chunks: List[str] = []
    remaining = raw
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


class TelegramBridge:
    def __init__(
        self,
        broadcast_event: BroadcastFn,
        tts_fn: TtsFn,
        get_desktop_client_count: ClientCountFn,
    ) -> None:
        self._broadcast = broadcast_event
        self._tts = tts_fn
        self._get_client_count = get_desktop_client_count

        self.pairing_code: str = self._new_code()
        self.running: bool = False
        self.connected: bool = False
        self.bot_username: str = ""
        self.bot_name: str = ""
        self.last_error: str = ""
        self.last_message_at: str = ""

        self._task: Optional[asyncio.Task[None]] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._active_token: str = ""
        self._offset: int = 0
        self._lock = asyncio.Lock()

    @staticmethod
    def _new_code() -> str:
        return f"{secrets.randbelow(900000) + 100000}"

    def regenerate_pairing_code(self) -> str:
        self.pairing_code = self._new_code()
        return self.pairing_code

    def status(self) -> Dict[str, Any]:
        cfg = load_config()
        allowed = _parse_allowed_ids(cfg.get("telegram_allowed_chat_ids", ""))
        return {
            "enabled": bool(cfg.get("telegram_enabled", False)),
            "running": self.running,
            "connected": self.connected,
            "bot_username": self.bot_username,
            "bot_name": self.bot_name,
            "paired_count": len(allowed),
            "paired_ids_preview": _mask_chat_ids(cfg.get("telegram_allowed_chat_ids", "")),
            "pairing_code": self.pairing_code,
            "desktop_clients": int(self._get_client_count()),
            "last_error": self.last_error,
            "last_message_at": self.last_message_at,
        }

    # --- Telegram HTTP API helpers ---
    @staticmethod
    async def _api_post(
        client: httpx.AsyncClient,
        token: str,
        method: str,
        payload: Dict[str, Any],
        timeout: float = 15.0,
    ) -> Dict[str, Any]:
        url = f"https://api.telegram.org/bot{token}/{method}"
        resp = await client.post(url, json=payload, timeout=timeout)
        data = resp.json() if resp.content else {}
        if resp.status_code != 200 or not data.get("ok"):
            desc = str(data.get("description") or f"HTTP {resp.status_code}")
            raise RuntimeError(f"Telegram {method}: {_sanitize(desc, token)}")
        return data

    async def verify_token(self, token: str) -> Dict[str, Any]:
        tok = (token or "").strip()
        if not tok:
            return {"ok": False, "error": "Token bot Telegram belum diisi."}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                data = await self._api_post(client, tok, "getMe", {}, timeout=10.0)
                info = data.get("result") or {}
                return {
                    "ok": True,
                    "id": info.get("id"),
                    "username": str(info.get("username") or ""),
                    "first_name": str(info.get("first_name") or ""),
                }
        except Exception as exc:
            return {"ok": False, "error": _sanitize(str(exc), tok)}

    async def _send_message(
        self,
        client: httpx.AsyncClient,
        token: str,
        chat_id: str,
        text: str,
        reply_to: Optional[int] = None,
    ) -> None:
        chunks = _split_chunks(text)
        for idx, chunk in enumerate(chunks):
            payload: Dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "disable_web_page_preview": True,
            }
            if reply_to and idx == 0:
                payload["reply_to_message_id"] = reply_to
            try:
                await self._api_post(client, token, "sendMessage", payload, timeout=15.0)
            except Exception as exc:
                print(f"[TELEGRAM_SEND_ERROR] {_sanitize(str(exc), token)}", file=sys.stderr, flush=True)

    async def _send_photo(
        self,
        client: httpx.AsyncClient,
        token: str,
        chat_id: str,
        jpeg_bytes: bytes,
        caption: str = "",
        reply_to: Optional[int] = None,
    ) -> None:
        url = f"https://api.telegram.org/bot{token}/sendPhoto"
        data: Dict[str, str] = {"chat_id": str(chat_id)}
        if caption:
            data["caption"] = caption[:1000]
        if reply_to:
            data["reply_to_message_id"] = str(reply_to)
        files = {"photo": ("screen.jpg", jpeg_bytes, "image/jpeg")}
        resp = await client.post(url, data=data, files=files, timeout=25.0)
        if resp.status_code != 200:
            raise RuntimeError(f"Telegram sendPhoto HTTP {resp.status_code}")

    async def _send_chat_action(
        self,
        client: httpx.AsyncClient,
        token: str,
        chat_id: str,
        action: str = "typing",
    ) -> None:
        try:
            await self._api_post(client, token, "sendChatAction", {"chat_id": chat_id, "action": action}, timeout=6.0)
        except Exception:
            pass

    async def _download_file(self, client: httpx.AsyncClient, token: str, file_id: str) -> bytes:
        meta = await self._api_post(client, token, "getFile", {"file_id": file_id}, timeout=12.0)
        file_path = str((meta.get("result") or {}).get("file_path") or "")
        if not file_path:
            raise RuntimeError("Path file Telegram kosong.")
        url = f"https://api.telegram.org/file/bot{token}/{file_path}"
        resp = await client.get(url, timeout=25.0)
        if resp.status_code != 200:
            raise RuntimeError(f"Unduh file Telegram gagal: HTTP {resp.status_code}")
        return resp.content

    async def _register_commands(self, client: httpx.AsyncClient, token: str) -> None:
        commands = [
            {"command": "aktif", "description": "Munculkan & bangunkan Akeno di layar laptop"},
            {"command": "tidur", "description": "Sembunyikan Akeno ke system tray laptop"},
            {"command": "ss", "description": "Ambil & kirim screenshot layar laptop sekarang"},
            {"command": "layar", "description": "Lihat & kirim screenshot layar laptop"},
            {"command": "piano", "description": "Mainkan piano otomatis di Roblox"},
            {"command": "term", "description": "Jalankan perintah terminal PowerShell di laptop"},
            {"command": "status", "description": "Cek status laptop, AI, suara & piano"},
            {"command": "batal", "description": "Hentikan suara & permainan piano"},
            {"command": "pair", "description": "Kunci bot ke akun pemilik (/pair KODE)"},
            {"command": "start", "description": "Panduan perintah Akeno Bot"},
        ]
        try:
            await self._api_post(client, token, "setMyCommands", {"commands": commands}, timeout=10.0)
        except Exception:
            pass

    def _launch_desktop_ui(self) -> bool:
        """Cold-launch Electron desktop UI on the laptop when no renderer client is attached."""
        electron_bin = DESKTOP_DIR / "node_modules" / ".bin" / "electron.cmd"
        npm_bin = shutil.which("npm.cmd") or shutil.which("npm")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
        try:
            if electron_bin.exists():
                subprocess.Popen(
                    [str(electron_bin), "."],
                    cwd=str(DESKTOP_DIR),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    creationflags=flags,
                )
                return True
            if npm_bin:
                subprocess.Popen(
                    [npm_bin, "start"],
                    cwd=str(DESKTOP_DIR),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    creationflags=flags,
                )
                return True
        except Exception as exc:
            print(f"[TELEGRAM_LAUNCH_UI_ERROR] {exc}", file=sys.stderr, flush=True)
        return False

    # --- Lifecycle ---
    async def sync_with_config(self) -> None:
        cfg = load_config()
        enabled = bool(cfg.get("telegram_enabled", False))
        token = str(cfg.get("telegram_bot_token", "") or "").strip()

        async with self._lock:
            if not enabled or not token:
                await self._stop_locked()
                self.connected = False
                self.bot_username = ""
                self.bot_name = ""
                self.last_error = "" if not enabled else "Token bot Telegram belum diisi."
                return

            if self.running and self._active_token == token and self._task and not self._task.done():
                return

            await self._stop_locked()
            self._active_token = token
            self._stop_event = asyncio.Event()
            self.running = True
            self.last_error = ""
            self._task = asyncio.create_task(self._poll_loop(token, self._stop_event))

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        self.running = False
        self.connected = False
        if self._stop_event:
            self._stop_event.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
        self._task = None
        self._stop_event = None
        self._active_token = ""

    async def _poll_loop(self, token: str, stop_event: asyncio.Event) -> None:
        backoff = 1.5
        try:
            async with httpx.AsyncClient(timeout=35.0) as client:
                # Verify bot identity & register slash commands
                try:
                    me = await self._api_post(client, token, "getMe", {}, timeout=12.0)
                    info = me.get("result") or {}
                    self.bot_username = str(info.get("username") or "")
                    self.bot_name = str(info.get("first_name") or "")
                    self.connected = True
                    self.last_error = ""
                    await self._register_commands(client, token)
                    # Skip stale backlog on fresh boot
                    try:
                        seed = await self._api_post(
                            client,
                            token,
                            "getUpdates",
                            {"offset": -1, "timeout": 0, "allowed_updates": ["message"]},
                            timeout=10.0,
                        )
                        items = seed.get("result") or []
                        if items:
                            self._offset = int(items[-1]["update_id"]) + 1
                    except Exception:
                        pass
                except Exception as exc:
                    self.connected = False
                    self.last_error = _sanitize(str(exc), token)
                    print(f"[TELEGRAM_INIT_ERROR] {self.last_error}", file=sys.stderr, flush=True)
                    if "401" in self.last_error or "Unauthorized" in self.last_error:
                        self.running = False
                        return

                while not stop_event.is_set():
                    try:
                        resp = await client.post(
                            f"https://api.telegram.org/bot{token}/getUpdates",
                            json={
                                "offset": self._offset,
                                "timeout": 25,
                                "allowed_updates": ["message"],
                            },
                            timeout=35.0,
                        )
                        if resp.status_code == 401:
                            self.connected = False
                            self.last_error = "Token Telegram tidak valid (401 Unauthorized)."
                            self.running = False
                            return
                        if resp.status_code == 409:
                            self.connected = False
                            self.last_error = "Konflik getUpdates (409): bot sedang berjalan di tempat lain."
                            await asyncio.sleep(5.0)
                            continue
                        if resp.status_code != 200:
                            self.connected = False
                            self.last_error = _sanitize(f"getUpdates HTTP {resp.status_code}", token)
                            await asyncio.sleep(min(15.0, backoff))
                            backoff = min(15.0, backoff * 1.5)
                            continue

                        data = resp.json()
                        if not data.get("ok"):
                            self.last_error = _sanitize(str(data.get("description") or "Unknown error"), token)
                            await asyncio.sleep(3.0)
                            continue

                        self.connected = True
                        self.last_error = ""
                        backoff = 1.5
                        for upd in data.get("result") or []:
                            uid = int(upd.get("update_id", 0))
                            if uid >= self._offset:
                                self._offset = uid + 1
                            msg = upd.get("message")
                            if isinstance(msg, dict):
                                try:
                                    await self._handle_message(client, token, msg)
                                except Exception as exc:
                                    err_txt = _sanitize(str(exc), token)
                                    self.last_error = err_txt
                                    print(f"[TELEGRAM_MSG_ERROR] {err_txt}", file=sys.stderr, flush=True)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        if stop_event.is_set():
                            break
                        self.connected = False
                        self.last_error = _sanitize(f"{type(exc).__name__}: {exc}", token)
                        await asyncio.sleep(min(12.0, backoff))
                        backoff = min(12.0, backoff * 1.5)
        except asyncio.CancelledError:
            pass
        finally:
            self.running = False
            self.connected = False

    async def send_test_ping(self, token_override: str = "") -> Dict[str, Any]:
        cfg = load_config()
        tok = (token_override or "").strip() or str(cfg.get("telegram_bot_token", "") or "").strip()
        if not tok:
            return {"ok": False, "error": "Token bot Telegram belum diisi."}
        info = await self.verify_token(tok)
        if not info.get("ok"):
            return info

        self.bot_username = info.get("username", "")
        self.bot_name = info.get("first_name", "")
        allowed = _parse_allowed_ids(cfg.get("telegram_allowed_chat_ids", ""))
        pinged = False
        if allowed:
            async with httpx.AsyncClient(timeout=12.0) as client:
                first_id = sorted(allowed)[0]
                await self._send_message(
                    client,
                    tok,
                    first_id,
                    "✨ Koneksi Telegram Akeno berhasil! Laptop siap menerima perintah.",
                )
                pinged = True
        return {
            "ok": True,
            "username": self.bot_username,
            "first_name": self.bot_name,
            "pinged": pinged,
            "pairing_code": self.pairing_code,
        }

    async def _send_instant_screenshot(
        self,
        client: httpx.AsyncClient,
        token: str,
        chat_id: str,
        msg_id: Optional[int],
        cfg: Dict[str, Any],
        transcript_label: str = "Telegram: /ss",
    ) -> None:
        if not bool(cfg.get("allow_screen_vision", True)):
            await self._send_message(
                client,
                token,
                chat_id,
                "🔒 Izin Screen-Awareness sedang dimatikan di Pengaturan → Sistem laptop.",
                reply_to=msg_id,
            )
            return

        await self._send_chat_action(client, token, chat_id, "upload_photo")
        try:
            jpeg_bytes, dims = await asyncio.to_thread(capture_screen_jpeg)
        except Exception as exc:
            await self._send_message(
                client,
                token,
                chat_id,
                f"❌ Gagal mengambil screenshot layar laptop: {_sanitize(str(exc), token)}",
                reply_to=msg_id,
            )
            return

        size_str = f"{dims[0]}x{dims[1]}" if isinstance(dims, (tuple, list)) and len(dims) == 2 else str(dims)
        now_str = dt.datetime.now().strftime("%H:%M:%S")
        pm = str(cfg.get("personality_mode", "onee_san")).lower()
        if pm == "tsundere":
            short_reply = "Hmph! Nih, screenshot layar laptopmu sudah kukirim. Jangan salah paham ya~"
            emo = "shy"
        elif pm == "cheerful":
            short_reply = "Ini dia screenshot layar laptopmu sekarang! Cakep banget~"
            emo = "happy"
        else:
            short_reply = "Ara ara~ Ini screenshot layar laptopmu saat ini."
            emo = "action"

        speak_laptop = bool(cfg.get("telegram_speak_on_laptop", True))
        auto_wake = bool(cfg.get("telegram_auto_wake_ui", True))
        audio_b64 = await self._tts(short_reply, cfg, emo, "auto") if speak_laptop else ""
        await self._broadcast(
            "telegram_reply",
            {
                "reply": short_reply,
                "speech_text": short_reply,
                "emotion": emo,
                "actions": [f"Screenshot dikirim ({size_str})"],
                "transcript": transcript_label,
                "audio_base64": audio_b64,
                "wake_ui": auto_wake,
            },
        )
        caption = f"📸 {short_reply}\n({now_str} • {size_str})"
        try:
            await self._send_photo(client, token, chat_id, jpeg_bytes, caption=caption, reply_to=msg_id)
        except Exception as exc:
            await self._send_message(
                client,
                token,
                chat_id,
                f"❌ Gagal mengunggah screenshot ke Telegram: {_sanitize(str(exc), token)}",
                reply_to=msg_id,
            )

    async def _send_vision_screenshot(
        self,
        client: httpx.AsyncClient,
        token: str,
        chat_id: str,
        msg_id: Optional[int],
        cfg: Dict[str, Any],
        prompt: str,
        transcript_label: str,
    ) -> None:
        if not bool(cfg.get("allow_screen_vision", True)):
            await self._send_message(
                client,
                token,
                chat_id,
                "🔒 Izin Screen-Awareness sedang dimatikan di Pengaturan → Sistem laptop.",
                reply_to=msg_id,
            )
            return

        await self._send_chat_action(client, token, chat_id, "upload_photo")
        eff_prompt = (prompt or "").strip() or "Lihat dan jelaskan singkat isi layarku."
        jpeg_bytes = b""
        try:
            jpeg_bytes, _ = await asyncio.to_thread(capture_screen_jpeg)
        except Exception:
            jpeg_bytes = b""

        result = await generate_vision_reply(eff_prompt, load_history(), cfg)
        reply = str(result.get("reply") or "...")
        speech_text = str(result.get("speech_text") or reply)
        speech_lang = str(result.get("speech_lang") or "auto")
        emotion = str(result.get("emotion") or "thinking")
        actions = list(result.get("actions") or [])
        append_history("user", f"[Telegram Layar] {eff_prompt}", "neutral")
        append_history("assistant", reply, emotion, actions)

        speak_laptop = bool(cfg.get("telegram_speak_on_laptop", True))
        auto_wake = bool(cfg.get("telegram_auto_wake_ui", True))
        audio_b64 = await self._tts(speech_text, cfg, emotion, speech_lang) if speak_laptop else ""
        await self._broadcast(
            "telegram_reply",
            {
                "reply": reply,
                "speech_text": speech_text,
                "emotion": emotion,
                "actions": actions,
                "transcript": transcript_label,
                "audio_base64": audio_b64,
                "wake_ui": auto_wake,
            },
        )
        if jpeg_bytes:
            try:
                await self._send_photo(client, token, chat_id, jpeg_bytes, caption=reply, reply_to=msg_id)
                return
            except Exception:
                pass
        await self._send_message(client, token, chat_id, reply, reply_to=msg_id)

    # --- Message Router ---
    async def _handle_message(
        self,
        client: httpx.AsyncClient,
        token: str,
        msg: Dict[str, Any],
    ) -> None:
        chat = msg.get("chat") or {}
        chat_id = str(chat.get("id", "")).strip()
        if not chat_id:
            return
        user_id = str((msg.get("from") or {}).get("id", "")).strip()
        msg_id = msg.get("message_id")
        text = str(msg.get("text") or msg.get("caption") or "").strip()
        voice = msg.get("voice") or msg.get("audio")

        cfg = load_config()
        allowed = _parse_allowed_ids(cfg.get("telegram_allowed_chat_ids", ""))

        # 1. Pairing flow (/pair <6-digit-code>)
        if text.lower().startswith("/pair"):
            parts = text.split()
            supplied = parts[1].strip() if len(parts) >= 2 else ""
            if supplied and secrets.compare_digest(supplied, self.pairing_code):
                new_allowed = set(allowed)
                new_allowed.add(chat_id)
                save_config({"telegram_allowed_chat_ids": ", ".join(sorted(new_allowed))})
                self.regenerate_pairing_code()
                self.last_message_at = dt.datetime.now().strftime("%H:%M:%S")
                await self._broadcast("window_show", {"source": "telegram"})
                await self._send_message(
                    client,
                    token,
                    chat_id,
                    "✅ Berhasil terhubung! Akun Telegram kamu sekarang dikunci sebagai pemilik laptop Akeno.\n\n"
                    "Kirim /start untuk melihat daftar perintah.",
                    reply_to=msg_id,
                )
            else:
                await self._send_message(
                    client,
                    token,
                    chat_id,
                    "❌ Kode pairing tidak cocok. Cek kode 6 digit di Pengaturan Akeno → Sistem → Telegram Remote Bridge.",
                    reply_to=msg_id,
                )
            return

        # 2. Strict owner-only gate
        if not allowed:
            await self._send_message(
                client,
                token,
                chat_id,
                "🔒 Bot Akeno belum dipasangkan dengan pemilik laptop.\n"
                "Buka Pengaturan Akeno → Sistem → Telegram Remote Bridge lalu kirim:\n"
                "/pair <kode>",
                reply_to=msg_id,
            )
            return

        if chat_id not in allowed and user_id not in allowed:
            await self._send_message(
                client,
                token,
                chat_id,
                "🔒 Akses ditolak. Bot ini terkunci untuk pemilik laptop.",
                reply_to=msg_id,
            )
            return

        self.last_message_at = dt.datetime.now().strftime("%H:%M:%S")
        speak_laptop = bool(cfg.get("telegram_speak_on_laptop", True))
        auto_wake = bool(cfg.get("telegram_auto_wake_ui", True))

        # 3. Voice note message
        if voice and isinstance(voice, dict) and voice.get("file_id"):
            await self._send_chat_action(client, token, chat_id, "typing")
            if auto_wake:
                await self._broadcast("telegram_thinking", {"transcript": "Telegram: [pesan suara]", "wake_ui": True})
            audio_bytes = await self._download_file(client, token, str(voice["file_id"]))
            mime = str(voice.get("mime_type") or "audio/ogg")
            result = await generate_voice_reply(audio_bytes, mime, load_history(), cfg)
            transcript = str(result.get("transcript") or "").strip()
            reply = str(result.get("reply") or "...")
            speech_text = str(result.get("speech_text") or reply)
            speech_lang = str(result.get("speech_lang") or "auto")
            emotion = str(result.get("emotion") or "neutral")
            actions = list(result.get("actions") or [])
            if transcript:
                append_history("user", f"[Telegram Suara] {transcript}", "neutral")
                append_history("assistant", reply, emotion, actions)
            audio_b64 = await self._tts(speech_text, cfg, emotion, speech_lang) if speak_laptop else ""
            await self._broadcast(
                "telegram_reply",
                {
                    "reply": reply,
                    "speech_text": speech_text,
                    "emotion": emotion,
                    "actions": actions,
                    "transcript": f"Telegram: {transcript}" if transcript else "Telegram: [pesan suara]",
                    "audio_base64": audio_b64,
                    "wake_ui": auto_wake,
                },
            )
            tg_lines = []
            if transcript:
                tg_lines.append(f"🎙️ \"{transcript}\"")
            tg_lines.append(reply)
            if actions:
                tg_lines.append("✅ Aksi di laptop: " + " • ".join(actions))
            out_voice = "\n\n".join(tg_lines)
            wants_ss = bool(cfg.get("allow_screen_vision", True)) and (
                any("screenshot" in str(a).lower() for a in actions) or _is_screenshot_request(transcript)
            )
            if wants_ss:
                try:
                    jpeg_bytes, _ = await asyncio.to_thread(capture_screen_jpeg)
                    await self._send_photo(client, token, chat_id, jpeg_bytes, caption=out_voice[:1000], reply_to=msg_id)
                    return
                except Exception:
                    pass
            await self._send_message(client, token, chat_id, out_voice, reply_to=msg_id)
            return

        if not text:
            return

        low = text.lower()
        cmd = low.split()[0].split("@")[0] if low.startswith("/") else ""
        arg = text[len(text.split()[0]) :].strip() if cmd else ""

        # 4. Authorized Slash Commands
        if cmd in ("/start", "/help"):
            desktop_state = "Aktif" if self._get_client_count() > 0 else "Standby (headless)"
            help_txt = (
                "✨ Akeno Remote Control — Laptop Terhubung\n"
                f"Status UI laptop: {desktop_state}\n\n"
                "Perintah cepat:\n"
                "/aktif — Munculkan & bangunkan Akeno di layar laptop\n"
                "/tidur — Sembunyikan Akeno ke system tray\n"
                "/ss — Ambil & kirim screenshot layar laptop sekarang\n"
                "/layar [pertanyaan] — Lihat & kirim screenshot + analisis layar\n"
                "/piano [lagu|list|stop] — Mainkan piano otomatis di Roblox\n"
                "/term <perintah> — Jalankan PowerShell di laptop (/cmd untuk CMD)\n"
                "/status — Cek info laptop, AI, suara & piano\n"
                "/batal — Hentikan suara & aksi piano di laptop\n\n"
                "Atau langsung ketik / kirim voice note apa saja — Akeno akan mengeksekusi perintah, bicara, dan berekspresi langsung di laptop!"
            )
            await self._send_message(client, token, chat_id, help_txt, reply_to=msg_id)
            return

        if cmd in ("/aktif", "/wake", "/on"):
            launched = False
            if self._get_client_count() == 0:
                launched = self._launch_desktop_ui()
                if launched:
                    await asyncio.sleep(2.2)
            await self._broadcast("window_show", {"source": "telegram"})
            pm = str(cfg.get("personality_mode", "onee_san")).lower()
            if pm == "tsundere":
                greet = "Hmph! B-bukan berarti aku kangen dipanggil dari Telegram ya... tapi aku sudah siap di laptop nih!"
                emo = "shy"
            elif pm == "cheerful":
                greet = "Yeay~! Akeno sudah aktif di layar laptop dan siap menemani kamu!"
                emo = "happy"
            else:
                greet = "Ara ara~ Aku sudah aktif dan muncul di layar laptop. Ada yang bisa kubantu?"
                emo = "wave"
            audio_b64 = await self._tts(greet, cfg, emo, "auto") if speak_laptop else ""
            await self._broadcast(
                "telegram_reply",
                {
                    "reply": greet,
                    "speech_text": greet,
                    "emotion": emo,
                    "actions": ["Diaktifkan via Telegram"],
                    "transcript": "Telegram: /aktif",
                    "audio_base64": audio_b64,
                    "wake_ui": True,
                },
            )
            suffix = " (membuka jendela aplikasi desktop...)" if launched else ""
            await self._send_message(
                client,
                token,
                chat_id,
                f"✨ Akeno sudah aktif dan muncul di layar laptop!{suffix}",
                reply_to=msg_id,
            )
            return

        if cmd in ("/tidur", "/hide", "/sleep"):
            await self._broadcast("window_hide", {"source": "telegram"})
            await self._send_message(
                client,
                token,
                chat_id,
                "🌙 Akeno disembunyikan ke system tray laptop. Bot Telegram tetap siaga — kirim /aktif kapan saja!",
                reply_to=msg_id,
            )
            return

        if cmd in ("/batal", "/stop"):
            piano_msg = ""
            try:
                from roblox_piano import get_piano_player

                res = get_piano_player().stop()
                piano_msg = str(res.get("message") or "")
            except Exception:
                pass
            await self._broadcast("stop_all", {"source": "telegram"})
            extra = f"\n{piano_msg}" if piano_msg else ""
            await self._send_message(
                client,
                token,
                chat_id,
                f"🛑 Suara & aksi piano di laptop dihentikan.{extra}",
                reply_to=msg_id,
            )
            return

        if cmd == "/status":
            sys_info = get_system_info()
            sys_parts = [
                f"{sys_info.get('date', '')} {sys_info.get('time', '')}".strip(),
                str(sys_info.get("os", "")),
            ]
            if sys_info.get("battery_percent") is not None:
                sys_parts.append(f"Baterai {sys_info['battery_percent']}%")
            if sys_info.get("ram_free_gb") is not None and sys_info.get("ram_total_gb") is not None:
                sys_parts.append(f"RAM {sys_info['ram_free_gb']}/{sys_info['ram_total_gb']} GB bebas")
            sys_txt = " | ".join(p for p in sys_parts if p)
            piano_txt = "-"
            try:
                from roblox_piano import get_piano_player

                ps = get_piano_player().status()
                piano_txt = "Bermain" if ps.get("playing") else "Standby"
            except Exception:
                pass
            rvc_txt = "Aktif" if cfg.get("rvc_enabled", True) else "Nonaktif"
            ui_txt = f"Terhubung ({self._get_client_count()} client)" if self._get_client_count() > 0 else "Standby (belum terbuka)"
            msg_out = (
                "📊 Status Laptop Akeno\n"
                f"• UI Desktop: {ui_txt}\n"
                f"• Otak AI: {cfg.get('provider', 'gemini')}\n"
                f"• Mesin Suara: {cfg.get('tts_provider', 'edge')} ({cfg.get('ninerouter_tts_model', '')})\n"
                f"• RVC GPU: {rvc_txt}\n"
                f"• Kepribadian: {cfg.get('personality_mode', 'onee_san')}\n"
                f"• Roblox Piano: {piano_txt}\n"
                f"• Sistem: {sys_txt}"
            )
            await self._send_message(client, token, chat_id, msg_out, reply_to=msg_id)
            return

        if cmd in ("/term", "/cmd", "/sh"):
            if not bool(cfg.get("allow_terminal_access", True)):
                await self._send_message(
                    client,
                    token,
                    chat_id,
                    "🔒 Izin akses terminal sedang dimatikan di Pengaturan → Sistem laptop.",
                    reply_to=msg_id,
                )
                return
            if not arg.strip():
                await self._send_message(
                    client,
                    token,
                    chat_id,
                    "Contoh: /term python --version\nAtau /cmd dir",
                    reply_to=msg_id,
                )
                return
            await self._send_chat_action(client, token, chat_id, "typing")
            sh = "cmd" if cmd == "/cmd" else "powershell"
            res = await asyncio.to_thread(
                run_terminal_command,
                arg.strip(),
                shell=sh,
                allow_terminal_access=True,
            )
            action_lbl = str(res.get("message") or res.get("error") or f"Terminal ({sh})")
            out = (res.get("stdout") or "").strip()
            err = (res.get("stderr") or res.get("error") or "").strip()
            exit_code = res.get("exit_code")
            summary = f"Exit {exit_code}" if exit_code is not None else ("OK" if res.get("ok") else "Ditolak/Gagal")
            reply_parts = [f"💻 {sh.upper()} ({summary})"]
            if out:
                reply_parts.append(out[:3200])
            if err:
                reply_parts.append(f"⚠️ {err[:1200]}")
            if not out and not err:
                reply_parts.append("(tidak ada output)")
            tg_reply = "\n\n".join(reply_parts)[:3800]
            await self._broadcast(
                "telegram_reply",
                {
                    "reply": action_lbl,
                    "speech_text": "",
                    "emotion": "action" if res.get("ok") else "surprised",
                    "actions": [action_lbl],
                    "transcript": f"Telegram: {cmd} {arg.strip()[:60]}",
                    "audio_base64": "",
                    "wake_ui": auto_wake,
                },
            )
            await self._send_message(client, token, chat_id, tg_reply, reply_to=msg_id)
            return

        if cmd == "/piano":
            from roblox_piano import get_piano_player

            player = get_piano_player()
            sub = arg.strip().lower()
            if not sub or sub == "list":
                songs = player.list_songs()
                lines = ["🎹 Lagu Roblox Virtual Piano:"]
                for s in songs:
                    lines.append(f"• `{s['id']}` — {s['title']} (~{s['duration_sec']}s)")
                lines.append("\nContoh: /piano fur_elise\nHentikan: /piano stop atau tekan F8 di laptop.")
                await self._send_message(client, token, chat_id, "\n".join(lines), reply_to=msg_id)
                return
            if sub == "stop":
                res = player.stop()
                await self._broadcast("stop_all", {"source": "telegram"})
                await self._send_message(client, token, chat_id, f"🛑 {res.get('message', 'Piano dihentikan.')}", reply_to=msg_id)
                return
            if not bool(cfg.get("allow_system_control", True)):
                await self._send_message(
                    client,
                    token,
                    chat_id,
                    "🔒 Izin kontrol sistem/piano Roblox sedang dimatikan di Pengaturan laptop.",
                    reply_to=msg_id,
                )
                return
            res = player.play_song(sub)
            if not res.get("ok"):
                await self._send_message(client, token, chat_id, f"❌ {res.get('error', 'Gagal memutar lagu.')}", reply_to=msg_id)
                return
            title = res.get("title", sub)
            note = str(res.get("message") or f"Memainkan {title} di Roblox!")
            await self._broadcast(
                "telegram_reply",
                {
                    "reply": note,
                    "speech_text": "",
                    "emotion": "action",
                    "actions": [f"Main piano: {title}"],
                    "transcript": f"Telegram: /piano {arg}",
                    "audio_base64": "",
                    "wake_ui": auto_wake,
                },
            )
            await self._send_message(
                client,
                token,
                chat_id,
                f"🎹 {note}\n(Tekan F8 di laptop atau kirim /piano stop untuk berhenti.)",
                reply_to=msg_id,
            )
            return

        if cmd in ("/ss", "/screenshot"):
            await self._send_instant_screenshot(
                client,
                token,
                chat_id,
                msg_id,
                cfg,
                transcript_label=f"Telegram: {cmd}",
            )
            return

        if cmd == "/layar":
            await self._send_vision_screenshot(
                client,
                token,
                chat_id,
                msg_id,
                cfg,
                prompt=arg,
                transcript_label=f"Telegram: /layar {arg}".strip(),
            )
            return

        # 5. Natural-language screenshot / screen-vision shortcut -> always send real photo!
        if _is_screenshot_request(text):
            if _VISION_ASK_RE.search(text):
                await self._send_vision_screenshot(
                    client,
                    token,
                    chat_id,
                    msg_id,
                    cfg,
                    prompt=text,
                    transcript_label=f"Telegram: {text}",
                )
            else:
                await self._send_instant_screenshot(
                    client,
                    token,
                    chat_id,
                    msg_id,
                    cfg,
                    transcript_label=f"Telegram: {text}",
                )
            return

        if is_screen_vision_request(text):
            await self._send_vision_screenshot(
                client,
                token,
                chat_id,
                msg_id,
                cfg,
                prompt=text,
                transcript_label=f"Telegram: {text}",
            )
            return

        # 6. Plain text chat/command (full desktop tools + memory + piano + TTS on laptop!)
        await self._send_chat_action(client, token, chat_id, "typing")
        if auto_wake:
            await self._broadcast(
                "telegram_thinking",
                {"transcript": f"Telegram: {text}", "wake_ui": True},
            )
        result = await generate_chat_reply(text, load_history(), cfg)
        reply = str(result.get("reply") or "...")
        speech_text = str(result.get("speech_text") or reply)
        speech_lang = str(result.get("speech_lang") or "auto")
        emotion = str(result.get("emotion") or "neutral")
        actions = list(result.get("actions") or [])

        append_history("user", f"[Telegram] {text}", "neutral")
        append_history("assistant", reply, emotion, actions)

        audio_b64 = await self._tts(speech_text, cfg, emotion, speech_lang) if speak_laptop else ""
        await self._broadcast(
            "telegram_reply",
            {
                "reply": reply,
                "speech_text": speech_text,
                "emotion": emotion,
                "actions": actions,
                "transcript": f"Telegram: {text}",
                "audio_base64": audio_b64,
                "wake_ui": auto_wake,
            },
        )

        out = reply
        if actions:
            out += "\n\n✅ Aksi di laptop: " + " • ".join(actions)
        if bool(cfg.get("allow_screen_vision", True)) and (
            any("screenshot" in str(a).lower() for a in actions) or _is_screenshot_request(text)
        ):
            try:
                jpeg_bytes, _ = await asyncio.to_thread(capture_screen_jpeg)
                await self._send_photo(client, token, chat_id, jpeg_bytes, caption=out[:1000], reply_to=msg_id)
                return
            except Exception:
                pass
        await self._send_message(client, token, chat_id, out, reply_to=msg_id)
