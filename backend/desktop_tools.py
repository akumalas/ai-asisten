"""Safe Windows desktop app discovery, launcher, media/volume controls, and direct fallback commands."""
from __future__ import annotations

import ctypes
import difflib
import json
import os
import platform
import re
import subprocess
import threading
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus

from long_term_memory import forget_memory, recall_memories, remember_fact
from vision_engine import save_screenshot_file

BACKEND_DIR = Path(__file__).resolve().parent
ACTION_LOG_PATH = BACKEND_DIR / "action_log.json"

_apps_lock = threading.Lock()
_cached_apps: List[Dict[str, str]] = []

# Friendly Indonesian/English aliases mapped to search terms or direct Windows commands
BUILTIN_ALIASES: Dict[str, Dict[str, str]] = {
    "chrome": {"display": "Google Chrome", "exec": "chrome", "keywords": "chrome google chrome browser"},
    "edge": {"display": "Microsoft Edge", "exec": "msedge", "keywords": "edge microsoft edge browser"},
    "firefox": {"display": "Mozilla Firefox", "exec": "firefox", "keywords": "firefox mozilla browser"},
    "vscode": {"display": "Visual Studio Code", "exec": "code", "keywords": "vscode vs code visual studio code coding editor"},
    "vs code": {"display": "Visual Studio Code", "exec": "code", "keywords": "vscode vs code visual studio code"},
    "notepad": {"display": "Notepad", "exec": "notepad.exe", "keywords": "notepad catatan teks"},
    "catatan": {"display": "Notepad", "exec": "notepad.exe", "keywords": "notepad catatan"},
    "kalkulator": {"display": "Calculator", "exec": "calc.exe", "keywords": "calc calculator kalkulator hitung"},
    "calculator": {"display": "Calculator", "exec": "calc.exe", "keywords": "calc calculator kalkulator"},
    "explorer": {"display": "File Explorer", "exec": "explorer.exe", "keywords": "explorer file explorer berkas folder"},
    "file explorer": {"display": "File Explorer", "exec": "explorer.exe", "keywords": "explorer file explorer"},
    "paint": {"display": "Paint", "exec": "mspaint.exe", "keywords": "paint mspaint gambar"},
    "settings": {"display": "Settings", "exec": "ms-settings:", "keywords": "settings pengaturan setelan windows"},
    "pengaturan": {"display": "Settings", "exec": "ms-settings:", "keywords": "settings pengaturan setelan"},
    "terminal": {"display": "Windows Terminal", "exec": "wt.exe", "keywords": "terminal cmd powershell"},
    "cmd": {"display": "Command Prompt", "exec": "cmd.exe", "keywords": "cmd command prompt"},
    "powershell": {"display": "PowerShell", "exec": "powershell.exe", "keywords": "powershell"},
    "task manager": {"display": "Task Manager", "exec": "taskmgr.exe", "keywords": "task manager taskmgr proses"},
    "spotify": {"display": "Spotify", "exec": "spotify:", "keywords": "spotify musik lagu"},
    "discord": {"display": "Discord", "exec": "discord:", "keywords": "discord chat suara"},
    "whatsapp": {"display": "WhatsApp", "exec": "whatsapp:", "keywords": "whatsapp wa pesan"},
    "wa": {"display": "WhatsApp", "exec": "whatsapp:", "keywords": "whatsapp wa pesan"},
    "steam": {"display": "Steam", "exec": "steam:", "keywords": "steam game"},
    "roblox": {"display": "Roblox Player", "exec": "roblox-player:", "keywords": "roblox game piano"},
    "word": {"display": "Microsoft Word", "exec": "winword", "keywords": "word microsoft word dokumen"},
    "excel": {"display": "Microsoft Excel", "exec": "excel", "keywords": "excel microsoft excel spreadsheet"},
    "powerpoint": {"display": "Microsoft PowerPoint", "exec": "powerpnt", "keywords": "powerpoint ppt presentasi"},
}

KNOWN_WEBSITES: Dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "yt": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "spotify web": "https://open.spotify.com",
    "chatgpt": "https://chatgpt.com",
    "instagram": "https://www.instagram.com",
    "tiktok": "https://www.tiktok.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://id.wikipedia.org",
    "netflix": "https://www.netflix.com",
    "whatsapp web": "https://web.whatsapp.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "google docs": "https://docs.google.com",
    "maps": "https://maps.google.com",
    "roblox": "https://www.roblox.com",
}

STANDARD_FOLDERS: Dict[str, Path] = {
    "desktop": Path.home() / "Desktop",
    "documents": Path.home() / "Documents",
    "dokumen": Path.home() / "Documents",
    "downloads": Path.home() / "Downloads",
    "unduhan": Path.home() / "Downloads",
    "pictures": Path.home() / "Pictures",
    "gambar": Path.home() / "Pictures",
    "music": Path.home() / "Music",
    "musik": Path.home() / "Music",
    "videos": Path.home() / "Videos",
    "video": Path.home() / "Videos",
    "home": Path.home(),
}

MEDIA_VK_CODES: Dict[str, int] = {
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "mute": 0xAD,
    "play_pause": 0xB3,
    "next_track": 0xB0,
    "prev_track": 0xB1,
}


def _log_action(tool: str, args: Dict[str, Any], result: str, ok: bool) -> None:
    try:
        entries: List[Dict[str, Any]] = []
        if ACTION_LOG_PATH.exists():
            data = json.loads(ACTION_LOG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                entries = data
        entries.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "tool": tool,
                "args": args,
                "ok": ok,
                "result": result[:300],
            }
        )
        entries = entries[-150:]
        ACTION_LOG_PATH.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def discover_windows_apps(force: bool = False) -> List[Dict[str, str]]:
    """Scan Start Menu shortcuts (.lnk) and UWP/Store apps (Get-StartApps)."""
    global _cached_apps
    with _apps_lock:
        if _cached_apps and not force:
            return list(_cached_apps)

    found: Dict[str, Dict[str, str]] = {}

    # 1. Start Menu .lnk shortcuts
    start_dirs = [
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / r"Microsoft\Windows\Start Menu\Programs",
        Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
    ]
    for base in start_dirs:
        try:
            if not base.exists():
                continue
            lnk_files = list(base.rglob("*.lnk"))
        except OSError:
            continue
        for lnk in lnk_files:
            name = lnk.stem.strip()
            low = name.lower()
            if not name or any(skip in low for skip in ("uninstall", "remove ", "help", "readme", "manual")):
                continue
            if low not in found:
                found[low] = {"name": name, "source": "shortcut", "target": str(lnk)}

    # 2. UWP / Microsoft Store apps via Get-StartApps
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            raw = json.loads(proc.stdout.strip())
            items = [raw] if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for item in items:
                name = str(item.get("Name", "")).strip()
                app_id = str(item.get("AppID", "")).strip()
                low = name.lower()
                if not name or not app_id or "uninstall" in low:
                    continue
                if low not in found:
                    found[low] = {"name": name, "source": "uwp", "target": app_id}
    except Exception:
        pass

    apps = sorted(found.values(), key=lambda x: x["name"].lower())
    with _apps_lock:
        _cached_apps = apps
    return list(apps)


def _match_app(query: str) -> Optional[Dict[str, str]]:
    q = query.strip().lower()
    if not q:
        return None
    apps = discover_windows_apps()

    # Exact match in discovered apps
    for app in apps:
        if app["name"].lower() == q:
            return app

    # Substring match in discovered apps (prefer shorter names so "Chrome" beats "Chrome Remote Desktop")
    subs = [app for app in apps if q in app["name"].lower()]
    if subs:
        subs.sort(key=lambda a: len(a["name"]))
        return subs[0]

    # Alias lookup -> try matching discovered apps first, then direct exec fallback
    alias = BUILTIN_ALIASES.get(q)
    if alias:
        target_kw = alias["display"].lower()
        for app in apps:
            if app["name"].lower() == target_kw or target_kw in app["name"].lower():
                return app
        return {"name": alias["display"], "source": "alias", "target": alias["exec"]}

    # Keyword alias partial match
    for a_key, a_info in BUILTIN_ALIASES.items():
        if q in a_info["keywords"] or a_key in q:
            target_kw = a_info["display"].lower()
            for app in apps:
                if target_kw in app["name"].lower():
                    return app
            return {"name": a_info["display"], "source": "alias", "target": a_info["exec"]}

    # Fuzzy match across discovered app names
    names = [a["name"] for a in apps]
    close = difflib.get_close_matches(query.strip(), names, n=1, cutoff=0.55)
    if close:
        target = close[0].lower()
        for app in apps:
            if app["name"].lower() == target:
                return app

    return None


def list_installed_apps(query: str = "") -> Dict[str, Any]:
    apps = discover_windows_apps()
    q = query.strip().lower()
    filtered = [a["name"] for a in apps if (not q or q in a["name"].lower())]
    return {
        "ok": True,
        "count": len(filtered),
        "apps": filtered[:40],
        "summary": f"Ditemukan {len(filtered)} aplikasi" + (f" cocok dengan '{query}'." if q else " di laptop."),
    }


def open_application(app_name: str, allow_app_launch: bool = True) -> Dict[str, Any]:
    if not allow_app_launch:
        msg = "Izin membuka aplikasi sedang dimatikan di Pengaturan."
        _log_action("open_application", {"app_name": app_name}, msg, False)
        return {"ok": False, "error": msg}

    match = _match_app(app_name)
    if not match:
        msg = f"Aplikasi '{app_name}' tidak ditemukan di laptop."
        _log_action("open_application", {"app_name": app_name}, msg, False)
        return {"ok": False, "error": msg}

    try:
        src = match["source"]
        target = match["target"]
        if src == "uwp":
            subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{target}"])
        elif src == "shortcut":
            os.startfile(target)
        elif src == "alias":
            if target.endswith(":"):
                os.startfile(target)
            else:
                try:
                    os.startfile(target)
                except OSError:
                    subprocess.Popen(target, shell=False)
        msg = f"Membuka {match['name']}"
        _log_action("open_application", {"app_name": app_name, "matched": match["name"]}, msg, True)
        return {"ok": True, "app": match["name"], "message": msg}
    except Exception as exc:
        msg = f"Gagal membuka {match['name']}: {exc}"
        _log_action("open_application", {"app_name": app_name}, msg, False)
        return {"ok": False, "error": msg}


def open_website(url_or_query: str, allow_app_launch: bool = True) -> Dict[str, Any]:
    if not allow_app_launch:
        msg = "Izin membuka website/aplikasi sedang dimatikan di Pengaturan."
        _log_action("open_website", {"url_or_query": url_or_query}, msg, False)
        return {"ok": False, "error": msg}

    raw = url_or_query.strip()
    low = raw.lower()
    if low in KNOWN_WEBSITES:
        url = KNOWN_WEBSITES[low]
        label = raw.title()
    elif re.match(r"^https?://", low):
        url = raw
        label = raw
    elif re.match(r"^[\w.-]+\.(com|id|org|net|io|dev|co|ai|tv|me|gg)(/.*)?$", low):
        url = f"https://{raw}"
        label = raw
    else:
        url = f"https://www.google.com/search?q={quote_plus(raw)}"
        label = f"pencarian '{raw}'"

    try:
        webbrowser.open(url)
        msg = f"Membuka {label}"
        _log_action("open_website", {"url": url}, msg, True)
        return {"ok": True, "url": url, "message": msg}
    except Exception as exc:
        msg = f"Gagal membuka website: {exc}"
        _log_action("open_website", {"url_or_query": url_or_query}, msg, False)
        return {"ok": False, "error": msg}


def open_folder(folder_name: str, allow_app_launch: bool = True) -> Dict[str, Any]:
    if not allow_app_launch:
        msg = "Izin membuka folder sedang dimatikan di Pengaturan."
        _log_action("open_folder", {"folder_name": folder_name}, msg, False)
        return {"ok": False, "error": msg}

    raw = folder_name.strip()
    low = raw.lower()
    target: Optional[Path] = STANDARD_FOLDERS.get(low)
    if target is None:
        candidate = Path(raw).expanduser()
        if candidate.exists() and candidate.is_dir():
            target = candidate

    if target is None or not target.exists():
        msg = f"Folder '{folder_name}' tidak ditemukan."
        _log_action("open_folder", {"folder_name": folder_name}, msg, False)
        return {"ok": False, "error": msg}

    try:
        os.startfile(str(target))
        msg = f"Membuka folder {target.name}"
        _log_action("open_folder", {"path": str(target)}, msg, True)
        return {"ok": True, "path": str(target), "message": msg}
    except Exception as exc:
        msg = f"Gagal membuka folder: {exc}"
        _log_action("open_folder", {"folder_name": folder_name}, msg, False)
        return {"ok": False, "error": msg}


def get_system_info() -> Dict[str, Any]:
    now = datetime.now()
    hari_id = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"][now.weekday()]
    bulan_id = [
        "Januari", "Februari", "Maret", "April", "Mei", "Juni",
        "Juli", "Agustus", "September", "Oktober", "November", "Desember",
    ][now.month - 1]
    info: Dict[str, Any] = {
        "ok": True,
        "date": f"{hari_id}, {now.day} {bulan_id} {now.year}",
        "time": now.strftime("%H:%M"),
        "os": f"{platform.system()} {platform.release()}",
    }

    # Optional battery & RAM summary on Windows
    try:
        ps = (
            "$b = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1; "
            "$o = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue; "
            "@{battery=if($b){$b.EstimatedChargeRemaining}else{$null};"
            "free_gb=if($o){[math]::Round($o.FreePhysicalMemory/1MB,1)}else{$null};"
            "total_gb=if($o){[math]::Round($o.TotalVisibleMemorySize/1MB,1)}else{$null}} | ConvertTo-Json -Compress"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            extra = json.loads(proc.stdout.strip())
            if extra.get("battery") is not None:
                info["battery_percent"] = extra["battery"]
            if extra.get("free_gb") is not None and extra.get("total_gb") is not None:
                info["ram_free_gb"] = extra["free_gb"]
                info["ram_total_gb"] = extra["total_gb"]
    except Exception:
        pass

    return info


def control_media_volume(action: str, allow_system_control: bool = True) -> Dict[str, Any]:
    if not allow_system_control:
        msg = "Izin kontrol volume/media sedang dimatikan di Pengaturan."
        _log_action("control_media_volume", {"action": action}, msg, False)
        return {"ok": False, "error": msg}

    key = action.strip().lower()
    vk = MEDIA_VK_CODES.get(key)
    if vk is None:
        msg = f"Aksi media/volume '{action}' tidak dikenal. Pilihan: {', '.join(MEDIA_VK_CODES)}"
        return {"ok": False, "error": msg}

    try:
        user32 = ctypes.windll.user32
        repeats = 4 if key in ("volume_up", "volume_down") else 1
        for _ in range(repeats):
            user32.keybd_event(vk, 0, 0, 0)
            user32.keybd_event(vk, 0, 2, 0)
        labels = {
            "volume_up": "Menaikkan volume",
            "volume_down": "Menurunkan volume",
            "mute": "Mute / unmute suara",
            "play_pause": "Play / pause media",
            "next_track": "Lagu berikutnya",
            "prev_track": "Lagu sebelumnya",
        }
        msg = labels.get(key, f"Menjalankan {key}")
        _log_action("control_media_volume", {"action": key}, msg, True)
        return {"ok": True, "action": key, "message": msg}
    except Exception as exc:
        msg = f"Gagal mengontrol media/volume: {exc}"
        _log_action("control_media_volume", {"action": key}, msg, False)
        return {"ok": False, "error": msg}


_DANGEROUS_TERMINAL_PATTERNS = [
    re.compile(r"\bformat\s+[a-z]:", re.IGNORECASE),
    re.compile(r"\bdiskpart\b", re.IGNORECASE),
    re.compile(r"\bclear-disk\b", re.IGNORECASE),
    re.compile(r"\brm\s+-[a-z]*r[a-z]*f?\s+/(?:\s|$|\*)", re.IGNORECASE),
    re.compile(r"\b(?:rmdir|rd)\s+/s\s+/q\s+[a-z]:\\?(?:windows|users|program\s+files)?\s*$", re.IGNORECASE),
    re.compile(r"\bdel\s+(?:/[a-z]\s+)*[a-z]:\\(?:windows|users|\*)", re.IGNORECASE),
    re.compile(r"\bremove-item\b[^\n]*-recurse[^\n]*[a-z]:\\?(?:windows|users)?(?:\s|$|\"|')", re.IGNORECASE),
    re.compile(r"\breg\s+delete\s+hklm\\system\b", re.IGNORECASE),
    re.compile(r"\bbcdedit\s+/delete\b", re.IGNORECASE),
    re.compile(r"\bcipher\s+/w:", re.IGNORECASE),
]


def _is_dangerous_command(command: str) -> bool:
    return any(pat.search(command) for pat in _DANGEROUS_TERMINAL_PATTERNS)


def run_terminal_command(
    command: str,
    shell: str = "powershell",
    cwd: str = "",
    timeout_sec: int = 30,
    visible: bool = False,
    allow_terminal_access: bool = True,
) -> Dict[str, Any]:
    """Execute a Windows PowerShell or CMD command with safety guardrails and logging."""
    if not allow_terminal_access:
        msg = "Izin akses terminal sedang dimatikan di Pengaturan → Sistem."
        _log_action("run_terminal_command", {"command": command[:80]}, msg, False)
        return {"ok": False, "error": msg}

    cmd = (command or "").strip()
    if not cmd:
        return {"ok": False, "error": "Perintah terminal tidak boleh kosong."}

    if _is_dangerous_command(cmd):
        msg = "Perintah diblokir oleh pengaman karena berpotensi merusak sistem/disk secara fatal."
        _log_action("run_terminal_command", {"command": cmd[:80]}, msg, False)
        return {"ok": False, "error": msg}

    sh = "cmd" if str(shell or "").strip().lower() in ("cmd", "command", "bat") else "powershell"
    work_dir = Path.home()
    if cwd and cwd.strip():
        cand = Path(cwd.strip()).expanduser()
        if cand.exists() and cand.is_dir():
            work_dir = cand

    if visible:
        try:
            args = (
                ["cmd.exe", "/k", cmd]
                if sh == "cmd"
                else ["powershell.exe", "-NoExit", "-Command", cmd]
            )
            subprocess.Popen(
                args,
                cwd=str(work_dir),
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            )
            msg = f"Membuka terminal ({sh}): {cmd[:50]}"
            _log_action("run_terminal_command", {"shell": sh, "cwd": str(work_dir), "command": cmd[:120], "visible": True}, msg, True)
            return {
                "ok": True,
                "visible": True,
                "shell": sh,
                "cwd": str(work_dir),
                "command": cmd,
                "message": msg,
            }
        except Exception as exc:
            msg = f"Gagal membuka terminal: {exc}"
            _log_action("run_terminal_command", {"shell": sh, "command": cmd[:80]}, msg, False)
            return {"ok": False, "error": msg}

    try:
        eff_timeout = max(1, min(120, int(timeout_sec)))
    except Exception:
        eff_timeout = 30

    args = (
        ["cmd.exe", "/c", cmd]
        if sh == "cmd"
        else ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd]
    )
    try:
        proc = subprocess.run(
            args,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=eff_timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = (proc.stdout or "").strip()[:4000]
        err = (proc.stderr or "").strip()[:4000]
        msg = f"Terminal ({sh}): {cmd[:55]} (exit {proc.returncode})"
        _log_action("run_terminal_command", {"shell": sh, "cwd": str(work_dir), "command": cmd[:120], "exit_code": proc.returncode}, msg, proc.returncode == 0)
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "shell": sh,
            "cwd": str(work_dir),
            "command": cmd,
            "stdout": out,
            "stderr": err,
            "message": msg,
        }
    except subprocess.TimeoutExpired:
        msg = f"Perintah terminal timeout setelah {eff_timeout} detik."
        _log_action("run_terminal_command", {"shell": sh, "command": cmd[:120]}, msg, False)
        return {"ok": False, "error": msg, "shell": sh, "command": cmd}
    except Exception as exc:
        msg = f"Gagal menjalankan terminal: {exc}"
        _log_action("run_terminal_command", {"shell": sh, "command": cmd[:120]}, msg, False)
        return {"ok": False, "error": msg, "shell": sh, "command": cmd}


def execute_tool(name: str, args: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    allow_app = bool(cfg.get("allow_app_launch", True))
    allow_sys = bool(cfg.get("allow_system_control", True))
    allow_term = bool(cfg.get("allow_terminal_access", True))
    if name == "open_application":
        return open_application(str(args.get("app_name", "")), allow_app_launch=allow_app)
    if name == "list_installed_apps":
        return list_installed_apps(str(args.get("query", "")))
    if name == "open_website":
        return open_website(str(args.get("url_or_query", "")), allow_app_launch=allow_app)
    if name == "open_folder":
        return open_folder(str(args.get("folder_name", "")), allow_app_launch=allow_app)
    if name == "get_system_info":
        return get_system_info()
    if name == "control_media_volume":
        return control_media_volume(str(args.get("action", "")), allow_system_control=allow_sys)
    if name == "remember_fact":
        return remember_fact(
            content=str(args.get("content", "")),
            category=str(args.get("category", "catatan")),
            user_name=str(args.get("user_name", "")),
        )
    if name == "recall_memories":
        return recall_memories(query=str(args.get("query", "")))
    if name == "forget_memory":
        return forget_memory(query_or_id=str(args.get("query_or_id", "")))
    if name == "take_screenshot":
        if not bool(cfg.get("allow_screen_vision", True)):
            msg = "Izin akses layar sedang dimatikan di Pengaturan."
            _log_action("take_screenshot", {}, msg, False)
            return {"ok": False, "error": msg}
        res = save_screenshot_file()
        _log_action("take_screenshot", {}, res.get("message") or res.get("error", ""), bool(res.get("ok")))
        return res
    if name == "play_roblox_piano":
        if not allow_sys:
            msg = "Izin kontrol sistem/piano Roblox sedang dimatikan di Pengaturan → Akses."
            _log_action("play_roblox_piano", args, msg, False)
            return {"ok": False, "error": msg}
        from roblox_piano import get_piano_player

        song_or_sheet = str(args.get("song_or_sheet", "") or "").strip()
        mode = str(args.get("mode", "auto") or "auto").strip().lower()
        try:
            speed = float(args.get("speed", 1.0) or 1.0)
        except Exception:
            speed = 1.0
        res = get_piano_player().play_auto(song_or_sheet, mode=mode, speed=speed)
        _log_action("play_roblox_piano", {"song_or_sheet": song_or_sheet[:80], "mode": mode, "speed": speed}, res.get("message") or res.get("error", ""), bool(res.get("ok")))
        return res
    if name == "stop_roblox_piano":
        from roblox_piano import get_piano_player

        res = get_piano_player().stop()
        _log_action("stop_roblox_piano", {}, res.get("message", ""), True)
        return res
    if name == "list_roblox_piano_songs":
        from roblox_piano import get_piano_player

        songs = get_piano_player().list_songs()
        return {"ok": True, "count": len(songs), "songs": songs}
    if name == "run_terminal_command":
        return run_terminal_command(
            command=str(args.get("command", "")),
            shell=str(args.get("shell", "powershell")),
            cwd=str(args.get("cwd", "")),
            timeout_sec=args.get("timeout_sec", 30),
            visible=bool(args.get("visible", False)),
            allow_terminal_access=allow_term,
        )
    return {"ok": False, "error": f"Tool '{name}' tidak tersedia."}


def get_tool_schemas() -> List[Dict[str, Any]]:
    """OpenAI / Ollama compatible tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": "open_application",
                "description": "Membuka aplikasi yang terinstal di laptop Windows (misal Chrome, VS Code, Notepad, Calculator, Spotify, Discord, Word, dll).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "app_name": {"type": "string", "description": "Nama aplikasi yang ingin dibuka."}
                    },
                    "required": ["app_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_installed_apps",
                "description": "Melihat daftar aplikasi yang terinstal di laptop Windows.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Kata kunci filter opsional."}
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "open_website",
                "description": "Membuka website (URL atau nama situs seperti youtube, google, github, gmail) atau mencari di Google.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url_or_query": {"type": "string", "description": "URL, nama situs, atau kata kunci pencarian."}
                    },
                    "required": ["url_or_query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "open_folder",
                "description": "Membuka folder di File Explorer (desktop, documents, downloads, pictures, music, videos, home, atau path folder).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "folder_name": {"type": "string", "description": "Nama folder atau path lengkap."}
                    },
                    "required": ["folder_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_system_info",
                "description": "Mengambil informasi waktu, tanggal, sistem operasi, baterai, dan RAM laptop saat ini.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "control_media_volume",
                "description": "Mengontrol volume atau pemutaran media Windows.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["volume_up", "volume_down", "mute", "play_pause", "next_track", "prev_track"],
                            "description": "Aksi kontrol media/volume.",
                        }
                    },
                    "required": ["action"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "remember_fact",
                "description": "Menyimpan fakta penting jangka panjang tentang pengguna (nama, hobi, preferensi, aplikasi favorit, pekerjaan, atau catatan penting) agar Akeno mengingatnya lintas sesi.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Isi fakta atau catatan singkat yang ingin diingat."},
                        "category": {
                            "type": "string",
                            "enum": ["identitas", "preferensi", "hobi", "aplikasi", "pekerjaan", "catatan"],
                            "description": "Kategori memori.",
                        },
                        "user_name": {"type": "string", "description": "Opsional: nama atau panggilan pengguna jika disebutkan."},
                    },
                    "required": ["content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "recall_memories",
                "description": "Mencari dan membaca kembali memori jangka panjang tentang pengguna.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Kata kunci pencarian opsional."}
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "forget_memory",
                "description": "Menghapus memori jangka panjang berdasarkan ID atau kata kunci.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_or_id": {"type": "string", "description": "ID memori atau kata kunci fakta yang ingin dilupakan."}
                    },
                    "required": ["query_or_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "take_screenshot",
                "description": "Mengambil tangkapan layar (screenshot) desktop Windows dan menyimpannya ke folder Pictures/Akeno_Screenshots.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "play_roblox_piano",
                "description": "Memainkan lagu secara otomatis di piano virtual Roblox menggunakan keyboard scan-code (DirectInput). Mendukung judul lagu bawaan (fur elise, canon in d, river flows, interstellar, unravel, happy birthday, twinkle), notasi Virtual Piano custom ([chord]), atau path file MIDI (.mid). Tekan F8 untuk berhenti.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "song_or_sheet": {
                            "type": "string",
                            "description": "Judul lagu bawaan, notasi Virtual Piano custom, atau path lengkap file .mid.",
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["auto", "song", "sheet", "midi"],
                            "description": "Jenis input (default: auto).",
                        },
                        "speed": {
                            "type": "string",
                            "description": "Kecepatan main sebagai angka desimal, mis. '1.0', '0.85', '1.2' (default: '1.0').",
                        },
                    },
                    "required": ["song_or_sheet"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "stop_roblox_piano",
                "description": "Menghentikan permainan piano otomatis di Roblox segera.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_roblox_piano_songs",
                "description": "Menampilkan daftar lagu piano bawaan yang bisa dimainkan otomatis di Roblox.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_terminal_command",
                "description": "Menjalankan perintah terminal Windows (PowerShell atau CMD) di laptop untuk cek file, git, python, node/npm, jaringan/ipconfig/ping, proses, menjalankan skrip, atau membuka jendela terminal terlihat (visible=true). Perintah berbahaya seperti format disk/hapus root diblokir.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Perintah PowerShell atau CMD yang akan dijalankan.",
                        },
                        "shell": {
                            "type": "string",
                            "enum": ["powershell", "cmd"],
                            "description": "Jenis shell (default: powershell).",
                        },
                        "cwd": {
                            "type": "string",
                            "description": "Folder kerja opsional (default: folder home pengguna).",
                        },
                        "timeout_sec": {
                            "type": "integer",
                            "description": "Batas waktu detik (1-120, default: 30).",
                        },
                        "visible": {
                            "type": "boolean",
                            "description": "Jika true, buka jendela console terminal interaktif di layar laptop.",
                        },
                    },
                    "required": ["command"],
                },
            },
        },
    ]


def try_direct_local_command(text: str, cfg: Dict[str, Any]) -> Optional[Tuple[str, str, List[str]]]:
    """Zero-API-key fallback for common Indonesian commands & long-term memory intents. Returns (reply, emotion, actions) or None."""
    raw = text.strip()
    low = raw.lower()
    if not low:
        return None

    # ---- Long-Term Memory Intents (zero-key local support) ----
    m_name = re.match(r"^(?:hai\s+|halo\s+|akeno\s+|tolong\s+)*(?:nama\s*ku|nama\s+saya|panggil\s+aku|panggil\s+saya)\s+(?:adalah\s+)?([a-zA-Z0-9\s\-']{2,40})[\.\!\?]*$", raw, flags=re.IGNORECASE)
    if m_name:
        user_name = m_name.group(1).strip().title()
        remember_fact(content=f"Nama pengguna adalah {user_name}", category="identitas", user_name=user_name)
        return (
            f"Ara ara~ Senang berkenalan denganmu, {user_name}! Akeno akan selalu mengingat namamu.",
            "happy",
            [f"Mengingat nama: {user_name}"],
        )

    m_rem = re.match(r"^(?:akeno\s+|tolong\s+|coba\s+)*(?:ingat\s+bahwa|ingat\s+ya|ingatlah|ingat|catat\s+bahwa|catat\s+ya|catat)\s+(.+?)[\.\!\?]*$", raw, flags=re.IGNORECASE)
    if m_rem:
        fact_txt = m_rem.group(1).strip()
        if fact_txt:
            cat = "preferensi" if any(w in fact_txt.lower() for w in ("suka", "favorit", "lebih suka", "benci", "gak suka", "tidak suka")) else "catatan"
            if any(w in fact_txt.lower() for w in ("hobi", "main game", "nonton", "musik", "anime")):
                cat = "hobi"
            elif any(w in fact_txt.lower() for w in ("vscode", "vs code", "chrome", "spotify", "discord", "aplikasi")):
                cat = "aplikasi"
            remember_fact(content=fact_txt, category=cat)
            return (
                f"Baik, Akeno sudah mencatat di memori: {fact_txt}. Tenang saja, aku tidak akan melupakannya~",
                "happy",
                ["Menyimpan memori baru"],
            )

    if any(k in low for k in ("siapa namaku", "siapa nama saya", "kamu ingat apa", "apa yang kamu ingat", "cek memori", "lihat memori", "daftar memori")):
        mem = recall_memories()
        uname = mem["profile"].get("user_name", "")
        facts = mem.get("facts", [])
        parts: List[str] = []
        if uname:
            parts.append(f"Tentu saja aku ingat~ Namamu {uname}.")
        if facts:
            items = "; ".join(str(f["content"]) for f in facts[:5])
            parts.append(f"Hal yang Akeno ingat: {items}.")
        if not parts:
            return (
                "Ara ara, memori Akeno masih kosong nih. Coba bilang 'namaku ...' atau 'ingat bahwa ...' ya!",
                "thinking",
                ["Mengecek memori"],
            )
        return (" ".join(parts), "happy", ["Mengecek memori"])

    m_forget = re.match(r"^(?:akeno\s+|tolong\s+)*lupakan\s+(?:tentang\s+|soal\s+)?(.+?)[\.\!\?]*$", raw, flags=re.IGNORECASE)
    if m_forget:
        kw = m_forget.group(1).strip()
        res = forget_memory(kw)
        if res["ok"]:
            return (f"Baik, Akeno sudah menghapus catatan tentang '{kw}' dari memori.", "neutral", [res["message"]])
        return (f"Akeno tidak menemukan catatan tentang '{kw}' di memori.", "thinking", [])

    # ---- Screenshot ----
    if any(k in low for k in ("ambil screenshot", "tangkap layar", "screenshot layar", "simpan screenshot", "foto layar")):
        if not bool(cfg.get("allow_screen_vision", True)):
            return ("Izin akses layar sedang dimatikan di Pengaturan ya.", "surprised", [])
        res = save_screenshot_file()
        if res.get("ok"):
            return (f"Baik~ Screenshot sudah Akeno simpan di folder Pictures/Akeno_Screenshots.", "action", [res["message"]])
        return (res.get("error", "Gagal mengambil screenshot."), "surprised", [])

    # ---- Roblox Virtual Piano Auto-Player ----
    if any(k in low for k in ("berhenti main piano", "stop piano", "hentikan piano", "stop main piano", "matikan piano")):
        from roblox_piano import get_piano_player

        res = get_piano_player().stop()
        return ("Baik~ Permainan piano di Roblox sudah Akeno hentikan.", "neutral", [res["message"]])

    if any(k in low for k in ("daftar lagu piano", "list lagu piano", "lagu piano apa saja", "lagu apa saja di piano")):
        from roblox_piano import get_piano_player

        songs = get_piano_player().list_songs()
        titles = ", ".join(s["title"] for s in songs)
        return (f"Akeno bisa memainkan lagu-lagu ini di piano Roblox: {titles}. Tinggal bilang 'mainkan piano <judul>' ya~", "happy", ["Daftar lagu piano"])

    m_piano = re.match(
        r"^(?:tolong\s+|akeno\s+|coba\s+)*(?:mainkan|main|bermain|play)\s+(?:lagu\s+)?piano(?:\s+(?:di\s+)?roblox)?(?:\s+(?:lagu\s+)?(.+?))?[\.\!\?]*$",
        raw,
        flags=re.IGNORECASE,
    )
    if m_piano:
        if not bool(cfg.get("allow_system_control", True)):
            return ("Izin kontrol sistem/piano Roblox sedang dimatikan di Pengaturan → Akses ya.", "surprised", [])
        from roblox_piano import get_piano_player

        target_song = (m_piano.group(1) or "fur elise").strip()
        target_song = re.sub(r"\s+di\s+roblox$", "", target_song, flags=re.IGNORECASE).strip() or "fur elise"
        res = get_piano_player().play_auto(target_song, mode="auto")
        if res.get("ok"):
            return (
                f"Ara ara~ Siap! Akeno akan memainkan '{res['title']}' di piano Roblox dalam beberapa detik. Tekan F8 kapan saja kalau mau berhenti ya~",
                "action",
                [f"Main piano: {res['title']}"],
            )
        return (res.get("error", "Lagu piano tidak ditemukan."), "thinking", [])

    # ---- Time / Date / System info ----
    if any(k in low for k in ("jam berapa", "pukul berapa", "tanggal berapa", "hari apa", "cek baterai", "info sistem", "baterai laptop")):
        info = get_system_info()
        parts = [f"Sekarang hari {info['date']}, pukul {info['time']}."]
        if "battery_percent" in info:
            parts.append(f"Baterai laptop kamu tersisa {info['battery_percent']}%.")
        if "ram_free_gb" in info and "ram_total_gb" in info:
            parts.append(f"RAM tersedia {info['ram_free_gb']} GB dari {info['ram_total_gb']} GB.")
        return (" ".join(parts), "happy", ["Cek info sistem"])

    # ---- Volume / Media ----
    if any(k in low for k in ("volume naik", "naikkan volume", "besarkan suara", "keraskan suara", "volume up")):
        res = control_media_volume("volume_up", bool(cfg.get("allow_system_control", True)))
        if res["ok"]:
            return ("Baik~ Volume laptop sudah Akeno naikkan sedikit.", "action", [res["message"]])
        return (res["error"], "surprised", [])
    if any(k in low for k in ("volume turun", "turunkan volume", "kecilkan suara", "volume down")):
        res = control_media_volume("volume_down", bool(cfg.get("allow_system_control", True)))
        if res["ok"]:
            return ("Baik, volume laptop sudah Akeno turunkan.", "action", [res["message"]])
        return (res["error"], "surprised", [])
    if any(k in low for k in ("mute", "bisukan", "matikan suara")):
        res = control_media_volume("mute", bool(cfg.get("allow_system_control", True)))
        if res["ok"]:
            return ("Sudah Akeno toggle mute suara laptopmu~", "action", [res["message"]])
        return (res["error"], "surprised", [])
    if any(k in low for k in ("pause", "jeda lagu", "lanjutkan lagu", "play lagu")):
        res = control_media_volume("play_pause", bool(cfg.get("allow_system_control", True)))
        if res["ok"]:
            return ("Baik, tombol play/pause sudah Akeno tekan.", "action", [res["message"]])
        return (res["error"], "surprised", [])

    # ---- List apps ----
    if any(k in low for k in ("daftar aplikasi", "list aplikasi", "aplikasi apa saja", "cek aplikasi")):
        res = list_installed_apps()
        sample = ", ".join(res["apps"][:10])
        return (f"Akeno menemukan {res['count']} aplikasi di laptopmu, misalnya: {sample}.", "happy", ["Daftar aplikasi"])

    # ---- Direct Terminal Command Fallback (terminal: / powershell: / ps: / cmd:) ----
    m_term = re.match(r"^(terminal|powershell|ps|cmd)\s*:\s*(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_term:
        prefix = m_term.group(1).lower()
        t_cmd = m_term.group(2).strip()
        sh = "cmd" if prefix == "cmd" else "powershell"
        res = run_terminal_command(t_cmd, shell=sh, allow_terminal_access=bool(cfg.get("allow_terminal_access", True)))
        if res.get("ok"):
            out_txt = (res.get("stdout") or "").strip()
            reply_txt = f"Perintah selesai (exit {res.get('exit_code', 0)})." + (f" Output: {out_txt[:350]}" if out_txt else "")
            return (reply_txt, "action", [res["message"]])
        err_txt = res.get("error") or res.get("stderr") or "Perintah gagal."
        return (f"Perintah gagal: {err_txt[:350]}", "surprised", [res.get("message", "Terminal gagal")])

    # ---- Open folder / website / app ----
    m = re.match(r"^(?:tolong\s+|akeno\s+|hana\s+|coba\s+)*(?:buka|bukakan|jalankan|nyalakan|open)\s+(?:folder\s+|aplikasi\s+|app\s+|website\s+|web\s+|situs\s+)?(.+?)[\.\!\?]*$", low)
    if m:
        target = m.group(1).strip()
        if target in STANDARD_FOLDERS:
            res = open_folder(target, bool(cfg.get("allow_app_launch", True)))
            if res["ok"]:
                return (f"Baik~ Akeno sudah membukakan folder {target.title()} untukmu.", "action", [res["message"]])
            return (res["error"], "surprised", [])
        if target in KNOWN_WEBSITES or re.match(r"^(https?://|[\w.-]+\.(com|id|org|net|io|dev|ai))", target):
            res = open_website(target, bool(cfg.get("allow_app_launch", True)))
            if res["ok"]:
                return (f"Baik~ {res['message']} sekarang ya.", "action", [res["message"]])
            return (res["error"], "surprised", [])
        res = open_application(target, bool(cfg.get("allow_app_launch", True)))
        if res["ok"]:
            return (f"Baik~ Akeno langsung membukakan {res['app']} untukmu!", "action", [res["message"]])
        return (f"Maaf, Akeno belum menemukan aplikasi '{target}' di laptopmu.", "thinking", [])

    # ---- Simple greeting ----
    if re.match(r"^(halo|hai|hi|hello|hey|pagi|siang|sore|malam|konnichiwa)\b", low):
        mem = recall_memories()
        uname = mem["profile"].get("user_name", "")
        greet = f"Ara ara~ Halo, {uname}!" if uname else "Ara ara~ Halo!"
        return (
            f"{greet} Aku Akeno, asisten VTuber pribadimu. Kamu bisa langsung suruh aku buka aplikasi seperti Chrome atau kalkulator, menyimpan catatan memori, atau hubungkan Gemini API / Ollama di Pengaturan agar obrolan kita makin cerdas~",
            "wave",
            [],
        )

    return None
