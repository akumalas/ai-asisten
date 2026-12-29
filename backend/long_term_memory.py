"""Persistent long-term memory store for Akeno VTuber Assistant."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

BACKEND_DIR = Path(__file__).resolve().parent
LONG_TERM_MEMORY_PATH = BACKEND_DIR / "long_term_memory.json"
MAX_FACTS = 100

VALID_CATEGORIES = ("identitas", "preferensi", "hobi", "aplikasi", "pekerjaan", "catatan")

_lock = threading.Lock()


def _default_data() -> Dict[str, Any]:
    return {
        "profile": {
            "user_name": "",
            "nickname": "",
            "notes": "",
        },
        "facts": [],
    }


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _load_unlocked() -> Dict[str, Any]:
    data = _default_data()
    if LONG_TERM_MEMORY_PATH.exists():
        try:
            saved = json.loads(LONG_TERM_MEMORY_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                if isinstance(saved.get("profile"), dict):
                    data["profile"].update(
                        {
                            "user_name": str(saved["profile"].get("user_name", "") or "").strip(),
                            "nickname": str(saved["profile"].get("nickname", "") or "").strip(),
                            "notes": str(saved["profile"].get("notes", "") or "").strip(),
                        }
                    )
                if isinstance(saved.get("facts"), list):
                    data["facts"] = [f for f in saved["facts"] if isinstance(f, dict) and f.get("content")]
        except Exception:
            pass
    return data


def _save_unlocked(data: Dict[str, Any]) -> None:
    LONG_TERM_MEMORY_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_memory() -> Dict[str, Any]:
    with _lock:
        return _load_unlocked()


def save_memory(data: Dict[str, Any]) -> Dict[str, Any]:
    with _lock:
        _save_unlocked(data)
        return data


def update_profile(
    user_name: Optional[str] = None,
    nickname: Optional[str] = None,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    with _lock:
        data = _load_unlocked()
        if user_name is not None:
            data["profile"]["user_name"] = user_name.strip()
        if nickname is not None:
            data["profile"]["nickname"] = nickname.strip()
        if notes is not None:
            data["profile"]["notes"] = notes.strip()
        _save_unlocked(data)
        return {"ok": True, "profile": dict(data["profile"]), "message": "Profil memori diperbarui."}


def remember_fact(content: str, category: str = "catatan", user_name: str = "") -> Dict[str, Any]:
    clean_content = (content or "").strip()
    clean_name = (user_name or "").strip()
    cat = (category or "catatan").strip().lower()
    if cat not in VALID_CATEGORIES:
        cat = "catatan"

    if not clean_content and not clean_name:
        return {"ok": False, "error": "Isi memori atau nama pengguna tidak boleh kosong."}

    with _lock:
        data = _load_unlocked()
        now = _now_iso()

        if clean_name:
            data["profile"]["user_name"] = clean_name

        saved_fact: Optional[Dict[str, Any]] = None
        if clean_content:
            low_new = clean_content.lower()
            for existing in data["facts"]:
                low_old = str(existing.get("content", "")).strip().lower()
                if low_old == low_new or (len(low_new) > 8 and (low_new in low_old or low_old in low_new)):
                    # Update existing entry instead of duplicating
                    if len(clean_content) >= len(str(existing.get("content", ""))):
                        existing["content"] = clean_content
                    if cat != "catatan" or not existing.get("category"):
                        existing["category"] = cat
                    existing["updated_at"] = now
                    saved_fact = existing
                    break

            if saved_fact is None:
                saved_fact = {
                    "id": f"mem_{uuid.uuid4().hex[:8]}",
                    "category": cat,
                    "content": clean_content,
                    "created_at": now,
                    "updated_at": now,
                }
                data["facts"].append(saved_fact)

            # Cap list cleanly at MAX_FACTS (keep most recently updated)
            if len(data["facts"]) > MAX_FACTS:
                data["facts"].sort(key=lambda f: str(f.get("updated_at", "")))
                data["facts"] = data["facts"][-MAX_FACTS:]

        _save_unlocked(data)
        summary = (
            f"Mengingat nama {clean_name}"
            if (clean_name and not clean_content)
            else f"Mengingat: {clean_content[:60]}"
        )
        return {
            "ok": True,
            "profile": dict(data["profile"]),
            "fact": saved_fact,
            "message": summary,
        }


def recall_memories(query: str = "") -> Dict[str, Any]:
    q = (query or "").strip().lower()
    tokens = [t for t in q.split() if len(t) > 1]
    with _lock:
        data = _load_unlocked()
        facts = list(data["facts"])
        facts.sort(key=lambda f: str(f.get("updated_at", "")), reverse=True)
        if tokens:
            matched = [
                f
                for f in facts
                if any(
                    tok in str(f.get("content", "")).lower() or tok in str(f.get("category", "")).lower()
                    for tok in tokens
                )
            ]
        else:
            matched = facts[:20]
        return {
            "ok": True,
            "profile": dict(data["profile"]),
            "count": len(matched),
            "facts": matched,
        }


def forget_memory(query_or_id: str) -> Dict[str, Any]:
    target = (query_or_id or "").strip()
    if not target:
        return {"ok": False, "error": "Sebutkan ID atau kata kunci memori yang ingin dihapus."}
    low = target.lower()
    with _lock:
        data = _load_unlocked()
        before = len(data["facts"])
        kept: List[Dict[str, Any]] = []
        removed: List[Dict[str, Any]] = []
        for f in data["facts"]:
            fid = str(f.get("id", ""))
            fcontent = str(f.get("content", "")).lower()
            if fid == target or (low and low in fcontent):
                removed.append(f)
            else:
                kept.append(f)
        data["facts"] = kept
        _save_unlocked(data)

    if len(removed) == 0:
        return {"ok": False, "error": f"Tidak menemukan memori yang cocok dengan '{target}'."}
    return {
        "ok": True,
        "removed_count": len(removed),
        "remaining_count": before - len(removed),
        "message": f"Menghapus {len(removed)} memori.",
    }


def clear_long_term_memory() -> None:
    with _lock:
        _save_unlocked(_default_data())


def build_memory_prompt_block() -> str:
    data = load_memory()
    profile = data.get("profile", {})
    facts = list(data.get("facts", []))
    facts.sort(key=lambda f: str(f.get("updated_at", "")), reverse=True)
    recent_facts = facts[:25]

    lines: List[str] = []
    if profile.get("user_name"):
        lines.append(f"- Nama pengguna: {profile['user_name']}")
    if profile.get("nickname"):
        lines.append(f"- Panggilan akrab: {profile['nickname']}")
    if profile.get("notes"):
        lines.append(f"- Catatan profil: {profile['notes']}")
    for f in recent_facts:
        cat = str(f.get("category", "catatan"))
        content = str(f.get("content", "")).strip()
        if content:
            lines.append(f"- [{cat}] {content}")

    if not lines:
        return "Memori jangka panjang tentang pengguna: (belum ada yang tersimpan — panggil remember_fact jika pengguna menyebutkan nama, hobi, preferensi, atau catatan penting)."
    return "Memori jangka panjang yang kamu ingat tentang pengguna:\n" + "\n".join(lines)
