"""Configuration & chat memory persistence for Akeno VTuber Assistant."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BACKEND_DIR / "config.json"
MEMORY_PATH = BACKEND_DIR / "memory.json"
MAX_HISTORY_TURNS = 30

_lock = threading.Lock()

DEFAULT_CONFIG: Dict[str, Any] = {
    "assistant_name": "Akeno",
    "personality_mode": "onee_san",  # "onee_san" | "tsundere" | "cheerful"
    "provider": "gemini",  # "gemini" | "9router" | "ollama" | "openai"
    "gemini_api_key": "",
    "gemini_model": "gemini-3.8-flash",
    "ninerouter_url": "http://127.0.0.1:20128/v1",
    "ninerouter_api_key": "",
    "ninerouter_model": "",
    "ollama_url": "http://127.0.0.1:11434",
    "ollama_model": "llama3.2",
    "openai_api_key": "",
    "openai_base_url": "https://api.openai.com/v1",
    "openai_model": "gpt-4o-mini",
    "tts_enabled": True,
    "tts_provider": "edge",  # "edge" | "9router"
    "ninerouter_tts_model": "gemini/gemini-3.1-flash-tts-preview",
    "tts_voice": "en-US-EmmaMultilingualNeural",
    "speech_language": "auto",  # "auto" | "id" | "ja_sub_id" | "en_sub_id" | "ja" | "en"
    "tts_rate": "+0%",
    "tts_pitch": "-2Hz",
    "tts_style_enabled": True,
    "tts_style_preset": "akeno_learned",
    "rvc_enabled": True,
    "rvc_model_name": "akeno",
    "rvc_pitch_shift": 0,
    "rvc_index_rate": 0.20,
    "rvc_idle_unload_sec": 180,
    "rvc_prewarm_on_startup": False,
    "allow_app_launch": True,
    "allow_system_control": True,
    "allow_screen_vision": True,
    "allow_terminal_access": True,
    "wake_word_enabled": False,
    "wake_word_phrases": "akeno, hey akeno, hai akeno, halo akeno",
    "character_scale": 1.0,
    "avatar_mode": "2d",
    "always_on_top": True,
    "clean_mode": False,
    "telegram_enabled": False,
    "telegram_bot_token": "",
    "telegram_allowed_chat_ids": "",
    "telegram_speak_on_laptop": True,
    "telegram_auto_wake_ui": True,
}

SECRET_KEYS = ("gemini_api_key", "openai_api_key", "ninerouter_api_key", "telegram_bot_token")


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}...{value[-4:]}"


def load_config() -> Dict[str, Any]:
    with _lock:
        cfg = dict(DEFAULT_CONFIG)
        if CONFIG_PATH.exists():
            try:
                saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    cfg.update(saved)
                    # Migrate old Hana defaults to Akeno cleanly
                    migrated = False
                    if str(cfg.get("assistant_name", "")).strip().lower() == "hana":
                        cfg["assistant_name"] = "Akeno"
                        migrated = True
                    if cfg.get("tts_rate") == "+5%" and cfg.get("tts_pitch") == "+4Hz":
                        cfg["tts_rate"] = "+0%"
                        cfg["tts_pitch"] = "-2Hz"
                        migrated = True
                    deprecated_gemini = ("", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash")
                    if str(cfg.get("gemini_model", "")).strip().lower() in deprecated_gemini:
                        cfg["gemini_model"] = "gemini-3.8-flash"
                        migrated = True
                    if str(cfg.get("avatar_mode", "")).strip().lower() != "2d":
                        cfg["avatar_mode"] = "2d"
                        migrated = True
                    if migrated:
                        try:
                            CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
                        except Exception:
                            pass
            except Exception:
                pass
        return cfg


def get_public_config() -> Dict[str, Any]:
    cfg = load_config()
    public = dict(cfg)
    for key in SECRET_KEYS:
        raw_val = str(cfg.get(key, "") or "")
        public[f"{key}_set"] = bool(raw_val.strip())
        public[key] = _mask_secret(raw_val) if raw_val.strip() else ""
    return public


def save_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    with _lock:
        cfg = dict(DEFAULT_CONFIG)
        if CONFIG_PATH.exists():
            try:
                saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    cfg.update(saved)
                    # Migrate old Hana defaults to Akeno cleanly
                    migrated = False
                    if str(cfg.get("assistant_name", "")).strip().lower() == "hana":
                        cfg["assistant_name"] = "Akeno"
                        migrated = True
                    if cfg.get("tts_rate") == "+5%" and cfg.get("tts_pitch") == "+4Hz":
                        cfg["tts_rate"] = "+0%"
                        cfg["tts_pitch"] = "-2Hz"
                        migrated = True
                    deprecated_gemini = ("", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash")
                    if str(cfg.get("gemini_model", "")).strip().lower() in deprecated_gemini:
                        cfg["gemini_model"] = "gemini-3.8-flash"
                        migrated = True
                    if str(cfg.get("avatar_mode", "")).strip().lower() != "2d":
                        cfg["avatar_mode"] = "2d"
                        migrated = True
                    if migrated:
                        try:
                            CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
                        except Exception:
                            pass
            except Exception:
                pass

        for key, value in updates.items():
            if key not in DEFAULT_CONFIG:
                continue
            if key in SECRET_KEYS:
                s = str(value or "").strip()
                # Ignore blank or masked placeholders so existing keys are preserved
                if not s or "..." in s or set(s) == {"*"}:
                    continue
                cfg[key] = s
            else:
                cfg[key] = value

        # Special flag to explicitly clear a secret key if user wants to remove it
        if updates.get("clear_gemini_api_key"):
            cfg["gemini_api_key"] = ""
        if updates.get("clear_openai_api_key"):
            cfg["openai_api_key"] = ""
        if updates.get("clear_telegram_bot_token"):
            cfg["telegram_bot_token"] = ""

        CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return get_public_config()


def load_history() -> List[Dict[str, Any]]:
    with _lock:
        if not MEMORY_PATH.exists():
            return []
        try:
            data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []


def append_history(role: str, content: str, emotion: str = "neutral", actions: List[str] | None = None) -> None:
    with _lock:
        history: List[Dict[str, Any]] = []
        if MEMORY_PATH.exists():
            try:
                data = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    history = data
            except Exception:
                history = []
        entry: Dict[str, Any] = {"role": role, "content": content, "emotion": emotion}
        if actions:
            entry["actions"] = actions
        history.append(entry)
        history = history[-(MAX_HISTORY_TURNS * 2) :]
        MEMORY_PATH.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")


def clear_history() -> None:
    with _lock:
        if MEMORY_PATH.exists():
            MEMORY_PATH.write_text("[]", encoding="utf-8")
