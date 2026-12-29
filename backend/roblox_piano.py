"""Roblox Virtual Piano Auto-Player (DirectInput hardware scan-code SendInput).

Supports:
  - 7 pitch-accurate built-in songs (note_name -> MIDI -> 61-key Roblox VP layout)
  - Custom Virtual Piano sheet strings ([chord], {arpeggio}, |, space, -, .)
  - Pure-Python Standard MIDI File (.mid) Format 0/1 parser (zero extra dependencies)
  - Automatic Roblox window focus + 2.5s countdown + instant F8 emergency stop
"""
from __future__ import annotations

import ctypes
import difflib
import re
import struct
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Standard 61-key Roblox Virtual Piano mapping (MIDI 36 C2 .. MIDI 96 C7)
VP_KEYS = "1!2@34$5%6^78*9(0qQwWeErtTyYuiIoOpPasSdDfgGhHjJklLzZxcCvVbBnm"
MIDI_MIN = 36
MIDI_MAX = 96  # 36 + 61 - 1

SHIFTED_SYMBOLS: Dict[str, str] = {
    "!": "1",
    "@": "2",
    "$": "4",
    "%": "5",
    "^": "6",
    "*": "8",
    "(": "9",
}

VK_LSHIFT = 0xA0
SCAN_LSHIFT = 0x2A
VK_F8 = 0x77
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
INPUT_KEYBOARD = 1

# Exact Windows 64-bit SendInput structures (sizeof(INPUT) == 40)
ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_u", _INPUT_UNION),
    ]


def _char_to_vk_and_shift(ch: str) -> Optional[Tuple[int, bool]]:
    if ch in SHIFTED_SYMBOLS:
        return ord(SHIFTED_SYMBOLS[ch]), True
    if "A" <= ch <= "Z":
        return ord(ch), True
    if "a" <= ch <= "z":
        return ord(ch.upper()), False
    if "0" <= ch <= "9":
        return ord(ch), False
    return None


def _vk_to_scan(vk: int) -> int:
    try:
        return int(ctypes.windll.user32.MapVirtualKeyW(vk, 0))
    except Exception:
        return 0


def _make_key_input(vk: int, key_up: bool = False, scan_override: Optional[int] = None) -> INPUT:
    scan = scan_override if scan_override is not None else _vk_to_scan(vk)
    flags = KEYEVENTF_SCANCODE | (KEYEVENTF_KEYUP if key_up else 0)
    return INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0))


def _send_inputs(items: List[INPUT]) -> None:
    if not items:
        return
    arr = (INPUT * len(items))(*items)
    ctypes.windll.user32.SendInput(len(items), arr, ctypes.sizeof(INPUT))


def release_shift() -> None:
    try:
        _send_inputs([_make_key_input(VK_LSHIFT, key_up=True, scan_override=SCAN_LSHIFT)])
    except Exception:
        pass


def send_chord(keys: str, hold_ms: int = 24) -> None:
    """Press a chord/single key using DirectInput hardware scan codes compatible with Roblox."""
    unshifted: List[int] = []
    shifted: List[int] = []
    for ch in keys:
        if ch not in VP_KEYS:
            continue
        info = _char_to_vk_and_shift(ch)
        if not info:
            continue
        vk, needs_shift = info
        if needs_shift:
            if vk not in shifted:
                shifted.append(vk)
        else:
            if vk not in unshifted:
                unshifted.append(vk)

    if not unshifted and not shifted:
        return

    try:
        if shifted:
            downs = [_make_key_input(VK_LSHIFT, key_up=False, scan_override=SCAN_LSHIFT)]
            downs.extend(_make_key_input(vk, key_up=False) for vk in shifted)
            _send_inputs(downs)
            time.sleep(0.008)
            ups = [_make_key_input(vk, key_up=True) for vk in reversed(shifted)]
            ups.append(_make_key_input(VK_LSHIFT, key_up=True, scan_override=SCAN_LSHIFT))
            if not unshifted:
                time.sleep(max(0.012, hold_ms / 1000.0))
            _send_inputs(ups)
            if unshifted:
                time.sleep(0.004)

        if unshifted:
            downs = [_make_key_input(vk, key_up=False) for vk in unshifted]
            _send_inputs(downs)
            time.sleep(max(0.012, hold_ms / 1000.0))
            ups = [_make_key_input(vk, key_up=True) for vk in reversed(unshifted)]
            _send_inputs(ups)
    except Exception:
        release_shift()


def is_f8_pressed() -> bool:
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(VK_F8) & 0x8000)
    except Exception:
        return False


def find_roblox_hwnd() -> int:
    try:
        user32 = ctypes.windll.user32
        found: List[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip().lower()
            if title == "roblox" or "roblox" in title:
                # Prefer actual game window over browser tabs when possible
                if title == "roblox":
                    found.insert(0, hwnd)
                elif "roblox player" in title:
                    found.insert(0, hwnd)
                else:
                    # Only include non-browser windows if title looks like Roblox client
                    if not any(b in title for b in ("chrome", "edge", "firefox", "opera", "brave", "code", "akeno")):
                        found.append(hwnd)
            return True

        user32.EnumWindows(_enum_cb, 0)
        return found[0] if found else 0
    except Exception:
        return 0


def focus_roblox_window() -> bool:
    hwnd = find_roblox_hwnd()
    if not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        SW_RESTORE = 9
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


# =========================================================
# Pitch <-> Roblox Virtual Piano Key Conversion
# =========================================================
_NOTE_OFFSETS: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}


def note_name_to_midi(name: str) -> int:
    m = re.match(r"^([A-Ga-g])([#b]?)(-?\d)$", name.strip())
    if not m:
        raise ValueError(f"Nama not tidak valid: '{name}'")
    letter = m.group(1).upper()
    acc = m.group(2)
    octave = int(m.group(3))
    midi = (octave + 1) * 12 + _NOTE_OFFSETS[letter]
    if acc == "#":
        midi += 1
    elif acc == "b":
        midi -= 1
    return midi


def midi_to_vp_key(midi: int) -> str:
    n = int(midi)
    while n < MIDI_MIN:
        n += 12
    while n > MIDI_MAX:
        n -= 12
    return VP_KEYS[n - MIDI_MIN]


# Event format: (time_sec, keys_str)
PianoEvent = Tuple[float, str]


def compile_timed_song(notes: List[Tuple[Any, float]], bpm: float = 120.0) -> List[PianoEvent]:
    """Compile sequence of (note_or_tuple_or_rest, duration_in_beats) into sorted (time_sec, vp_keys)."""
    sec_per_beat = 60.0 / max(30.0, float(bpm))
    events: List[PianoEvent] = []
    t = 0.0
    for item, beats in notes:
        dur = max(0.05, float(beats)) * sec_per_beat
        if item is not None and item != "":
            names = [item] if isinstance(item, str) else list(item)
            keys_list: List[str] = []
            for nm in names:
                if not nm:
                    continue
                k = midi_to_vp_key(note_name_to_midi(nm))
                if k not in keys_list:
                    keys_list.append(k)
            if keys_list:
                events.append((t, "".join(keys_list)))
        t += dur
    return events


# =========================================================
# Curated Pitch-Accurate Built-in Songs
# =========================================================
def _fur_elise_notes() -> List[Tuple[Any, float]]:
    return [
        # Theme A (E minor-ish A minor)
        ("E5", 0.5), ("D#5", 0.5), ("E5", 0.5), ("D#5", 0.5), ("E5", 0.5), ("B4", 0.5), ("D5", 0.5), ("C5", 0.5),
        (("A2", "E3", "A4"), 1.0), ("C3", 0.5), ("E3", 0.5), ("A4", 0.5), ("B4", 0.5),
        (("E2", "B2", "G#4"), 1.0), ("E3", 0.5), ("G#4", 0.5), ("B4", 0.5), ("C5", 0.5),
        (("A2", "E3", "E4"), 1.0), ("E3", 0.5), ("E5", 0.5), ("D#5", 0.5),
        ("E5", 0.5), ("D#5", 0.5), ("E5", 0.5), ("B4", 0.5), ("D5", 0.5), ("C5", 0.5),
        (("A2", "E3", "A4"), 1.0), ("C3", 0.5), ("E3", 0.5), ("A4", 0.5), ("B4", 0.5),
        (("E2", "B2", "G#4"), 1.0), ("C5", 0.5), ("B4", 0.5),
        (("A2", "E3", "A4"), 1.5),
        # Section B
        ("B4", 0.5), ("C5", 0.5), ("D5", 0.5),
        (("C3", "G3", "E5"), 1.0), ("G4", 0.5), ("F5", 0.5), ("E5", 0.5),
        (("G2", "D3", "D5"), 1.0), ("F4", 0.5), ("E5", 0.5), ("D5", 0.5),
        (("A2", "E3", "C5"), 1.0), ("E4", 0.5), ("D5", 0.5), ("C5", 0.5),
        (("E2", "B2", "B4"), 1.5), ("E5", 0.5), ("D#5", 0.5),
        # Reprise A
        ("E5", 0.5), ("D#5", 0.5), ("E5", 0.5), ("B4", 0.5), ("D5", 0.5), ("C5", 0.5),
        (("A2", "E3", "A4"), 1.0), ("C3", 0.5), ("E3", 0.5), ("A4", 0.5), ("B4", 0.5),
        (("E2", "B2", "G#4"), 1.0), ("C5", 0.5), ("B4", 0.5),
        (("A2", "E3", "A4"), 2.0),
    ]


def _canon_in_d_notes() -> List[Tuple[Any, float]]:
    return [
        # Opening chords + descending melody
        (("D3", "A3", "F#5"), 2.0), (("A2", "E3", "E5"), 2.0),
        (("B2", "F#3", "D5"), 2.0), (("F#2", "C#3", "C#5"), 2.0),
        (("G2", "D3", "B4"), 2.0), (("D2", "A2", "A4"), 2.0),
        (("G2", "D3", "B4"), 2.0), (("A2", "E3", "C#5"), 2.0),
        # Variation 1 (flowing quarters & eighths)
        (("D3", "F#4", "D5"), 1.0), ("F#5", 0.5), ("G5", 0.5),
        (("A2", "E4", "A4"), 1.0), ("E5", 0.5), ("D5", 0.5),
        (("B2", "D4", "B4"), 1.0), ("D5", 0.5), ("C#5", 0.5),
        (("F#2", "C#4", "A4"), 1.0), ("A4", 0.5), ("B4", 0.5),
        (("G2", "D4", "G4"), 1.0), ("B4", 0.5), ("A4", 0.5),
        (("D2", "F#4", "D4"), 1.0), ("F#4", 0.5), ("G4", 0.5),
        (("G2", "G4", "B4"), 1.0), ("D5", 0.5), ("B4", 0.5),
        (("A2", "A4", "C#5"), 1.0), ("E5", 0.5), ("A4", 0.5),
        # Climax phrase
        (("D3", "A3", "D5"), 0.5), ("F#5", 0.5), ("A5", 0.5), ("F#5", 0.5),
        (("A2", "E3", "E5"), 0.5), ("G5", 0.5), ("F#5", 0.5), ("E5", 0.5),
        (("B2", "F#3", "D5"), 0.5), ("C#5", 0.5), ("D5", 0.5), ("F#5", 0.5),
        (("F#2", "C#3", "C#5"), 0.5), ("A4", 0.5), ("B4", 0.5), ("C#5", 0.5),
        (("G2", "D3", "B4"), 0.5), ("D5", 0.5), ("G5", 0.5), ("F#5", 0.5),
        (("D2", "A2", "F#5"), 0.5), ("D5", 0.5), ("E5", 0.5), ("F#5", 0.5),
        (("G2", "D3", "G5"), 0.5), ("D5", 0.5), ("B4", 0.5), ("D5", 0.5),
        (("A2", "E3", "C#5"), 1.0), (("D3", "F#3", "A3", "D4", "F#5"), 2.5),
    ]


def _river_flows_notes() -> List[Tuple[Any, float]]:
    return [
        # Intro motif (F# minor / A major)
        (("F#3", "A5"), 0.5), ("G#5", 0.5), ("A5", 0.5), ("G#5", 0.5), ("A5", 0.5), ("E5", 0.5), ("A5", 0.5), ("D5", 0.5),
        (("D3", "A4"), 1.0), ("C#5", 0.5), ("E5", 0.5), ("A5", 0.5), ("B5", 0.5),
        (("A2", "E5"), 1.0), ("A4", 0.5), ("B4", 0.5), ("C#5", 0.5), ("D5", 0.5),
        (("E2", "B4"), 1.5), (None, 0.5),
        # Repeat with flowing arpeggio
        (("F#3", "C#4", "A5"), 0.5), ("G#5", 0.5), ("A5", 0.5), ("G#5", 0.5), ("A5", 0.5), ("E5", 0.5), ("A5", 0.5), ("D5", 0.5),
        (("D3", "A3", "A4"), 1.0), ("C#5", 0.5), ("E5", 0.5), ("A5", 0.5), ("B5", 0.5),
        (("A2", "E3", "E5"), 1.0), ("D5", 0.5), ("C#5", 0.5), ("B4", 0.5), ("A4", 0.5),
        (("E2", "B2", "G#4"), 2.0),
        # Gentle flowing chorus
        (("F#3", "A4"), 0.5), ("C#5", 0.5), ("E5", 0.5), ("A5", 0.5),
        (("D3", "F#4"), 0.5), ("A4", 0.5), ("D5", 0.5), ("F#5", 0.5),
        (("A2", "E4"), 0.5), ("A4", 0.5), ("C#5", 0.5), ("E5", 0.5),
        (("E2", "B3"), 0.5), ("E4", 0.5), ("G#4", 0.5), ("B4", 0.5),
        (("F#3", "C#4", "A5"), 2.5),
    ]


def _interstellar_notes() -> List[Tuple[Any, float]]:
    return [
        # Hypnotic 3/4 Cornfield Chase arpeggio building up
        ("A4", 0.5), ("E5", 0.5), ("A4", 0.5), ("E5", 0.5), ("A4", 0.5), ("E5", 0.5),
        ("B4", 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5),
        ("C5", 0.5), ("E5", 0.5), ("C5", 0.5), ("E5", 0.5), ("C5", 0.5), ("E5", 0.5),
        ("D5", 0.5), ("E5", 0.5), ("D5", 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5),
        # Add deep bass chords
        (("F2", "F3", "A4"), 0.5), ("E5", 0.5), ("A4", 0.5), ("E5", 0.5), ("A4", 0.5), ("E5", 0.5),
        (("G2", "G3", "B4"), 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5),
        (("A2", "A3", "C5"), 0.5), ("E5", 0.5), ("C5", 0.5), ("E5", 0.5), ("C5", 0.5), ("E5", 0.5),
        (("E2", "E3", "D5"), 0.5), ("E5", 0.5), ("D5", 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5),
        # Dramatic peak octaves
        (("F2", "C3", "A4", "A5"), 0.5), ("E5", 0.5), ("A4", 0.5), ("E5", 0.5), ("A4", 0.5), ("E5", 0.5),
        (("G2", "D3", "B4", "B5"), 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5), ("B4", 0.5), ("E5", 0.5),
        (("A2", "E3", "C5", "C6"), 0.5), ("E5", 0.5), ("C5", 0.5), ("E5", 0.5), ("C5", 0.5), ("E5", 0.5),
        (("E2", "B2", "B4", "E5", "G5"), 3.0),
    ]


def _unravel_notes() -> List[Tuple[Any, float]]:
    return [
        # Iconic "Oshiete, oshiete yo..." intro (G minor)
        ("A#4", 0.75), ("A#4", 0.5), ("A4", 0.75), ("G4", 0.75), ("F4", 0.75), ("G4", 0.5), ("A4", 1.5),
        ("G4", 0.5), ("F4", 0.5), ("D#4", 1.0), ("D4", 0.75), ("D#4", 0.75), ("F4", 1.5),
        # Second phrase with left-hand chords
        (("G2", "D3", "A#4"), 0.75), ("A#4", 0.5), ("A4", 0.75),
        (("F2", "C3", "G4"), 0.75), ("F4", 0.75), ("G4", 0.5), ("A4", 1.5),
        (("D#2", "A#2", "G4"), 0.5), ("F4", 0.5), ("D#4", 1.0),
        (("D2", "A2", "D4"), 0.75), ("D#4", 0.75), ("F4", 1.25),
        # Emotional lift
        (("G2", "D3", "G4", "D5"), 1.0), ("C5", 0.5), ("A#4", 0.75),
        (("F2", "C3", "A4"), 1.0), ("G4", 0.5), ("A4", 0.75),
        (("D#2", "A#2", "A#4"), 1.0), ("A4", 0.5), ("G4", 0.75),
        (("G2", "D3", "A#3", "G4"), 2.5),
    ]


def _happy_birthday_notes() -> List[Tuple[Any, float]]:
    return [
        ("C4", 0.75), ("C4", 0.25), (("C3", "E3", "D4"), 1.0), ("C4", 1.0), ("F4", 1.0), (("F3", "A3", "E4"), 2.0),
        ("C4", 0.75), ("C4", 0.25), (("G3", "B3", "D4"), 1.0), ("C4", 1.0), ("G4", 1.0), (("C3", "G3", "F4"), 2.0),
        ("C4", 0.75), ("C4", 0.25), (("C3", "E3", "C5"), 1.0), ("A4", 1.0), (("F3", "A3", "F4"), 1.0), ("E4", 1.0), ("D4", 1.75),
        ("A#4", 0.75), ("A#4", 0.25), (("F3", "C4", "A4"), 1.0), ("F4", 1.0), (("G3", "C4", "G4"), 1.0), (("F3", "A3", "C4", "F4"), 2.5),
    ]


def _twinkle_notes() -> List[Tuple[Any, float]]:
    return [
        (("C3", "G3", "C4"), 1.0), ("C4", 1.0), (("F3", "A3", "G4"), 1.0), ("G4", 1.0),
        (("C3", "G3", "A4"), 1.0), ("A4", 1.0), (("C3", "G3", "G4"), 2.0),
        (("F3", "A3", "F4"), 1.0), ("F4", 1.0), (("C3", "G3", "E4"), 1.0), ("E4", 1.0),
        (("G2", "D3", "D4"), 1.0), ("D4", 1.0), (("C3", "G3", "C4"), 2.0),
        (("C3", "G3", "G4"), 1.0), ("G4", 1.0), (("F3", "A3", "F4"), 1.0), ("F4", 1.0),
        (("C3", "G3", "E4"), 1.0), ("E4", 1.0), (("G2", "D3", "D4"), 2.0),
        (("C3", "G3", "G4"), 1.0), ("G4", 1.0), (("F3", "A3", "F4"), 1.0), ("F4", 1.0),
        (("C3", "G3", "E4"), 1.0), ("E4", 1.0), (("G2", "D3", "D4"), 2.0),
        (("C3", "G3", "C4"), 1.0), ("C4", 1.0), (("F3", "A3", "G4"), 1.0), ("G4", 1.0),
        (("C3", "G3", "A4"), 1.0), ("A4", 1.0), (("C3", "G3", "G4"), 2.0),
        (("F3", "A3", "F4"), 1.0), ("F4", 1.0), (("C3", "G3", "E4"), 1.0), ("E4", 1.0),
        (("G2", "D3", "D4"), 1.0), ("D4", 1.0), (("C3", "E3", "G3", "C4"), 2.5),
    ]


BUILTIN_SONGS: Dict[str, Dict[str, Any]] = {
    "fur_elise": {
        "id": "fur_elise",
        "title": "Für Elise (Beethoven)",
        "bpm": 124,
        "aliases": ["fur elise", "fuer elise", "elise", "beethoven"],
        "builder": _fur_elise_notes,
    },
    "canon_in_d": {
        "id": "canon_in_d",
        "title": "Canon in D (Pachelbel)",
        "bpm": 96,
        "aliases": ["canon in d", "canon", "pachelbel"],
        "builder": _canon_in_d_notes,
    },
    "river_flows": {
        "id": "river_flows",
        "title": "River Flows in You (Yiruma)",
        "bpm": 102,
        "aliases": ["river flows", "river flows in you", "yiruma"],
        "builder": _river_flows_notes,
    },
    "interstellar": {
        "id": "interstellar",
        "title": "Interstellar — Cornfield Chase",
        "bpm": 116,
        "aliases": ["interstellar", "cornfield chase", "hans zimmer"],
        "builder": _interstellar_notes,
    },
    "unravel": {
        "id": "unravel",
        "title": "Unravel (Tokyo Ghoul)",
        "bpm": 112,
        "aliases": ["unravel", "tokyo ghoul", "oshiete"],
        "builder": _unravel_notes,
    },
    "happy_birthday": {
        "id": "happy_birthday",
        "title": "Happy Birthday",
        "bpm": 116,
        "aliases": ["happy birthday", "ulang tahun", "selamat ulang tahun", "hbd"],
        "builder": _happy_birthday_notes,
    },
    "twinkle": {
        "id": "twinkle",
        "title": "Twinkle Twinkle Little Star",
        "bpm": 108,
        "aliases": ["twinkle", "twinkle twinkle", "bintang kecil", "little star"],
        "builder": _twinkle_notes,
    },
}


def resolve_song_id(query: str) -> Optional[str]:
    q = (query or "").strip().lower()
    if not q:
        return None
    if q in BUILTIN_SONGS:
        return q
    for sid, meta in BUILTIN_SONGS.items():
        if q == meta["title"].lower() or q in meta["aliases"]:
            return sid
    for sid, meta in BUILTIN_SONGS.items():
        if any(a in q for a in meta["aliases"]) or q in meta["title"].lower():
            return sid
    candidates = list(BUILTIN_SONGS.keys()) + [a for m in BUILTIN_SONGS.values() for a in m["aliases"]]
    close = difflib.get_close_matches(q, candidates, n=1, cutoff=0.55)
    if close:
        hit = close[0]
        if hit in BUILTIN_SONGS:
            return hit
        for sid, meta in BUILTIN_SONGS.items():
            if hit in meta["aliases"]:
                return sid
    return None


# =========================================================
# Custom Virtual Piano Sheet Parser
# =========================================================
def parse_vp_sheet(sheet: str, bpm: float = 120.0) -> List[PianoEvent]:
    """Parse standard Virtual Piano sheet notation into (time_sec, keys) events.

    Syntax:
      - [tuo]   : chord played simultaneously
      - {tuo}   : fast arpeggio
      - space   : short beat pause
      - |       : bar pause
      - - or .  : half-beat pause
      - single  : single VP key
    """
    text = (sheet or "").strip()
    if not text:
        return []
    sec_per_step = (60.0 / max(30.0, float(bpm))) * 0.42
    events: List[PianoEvent] = []
    i = 0
    t = 0.0
    n = len(text)

    while i < n:
        ch = text[i]
        if ch == "[":
            end = text.find("]", i + 1)
            if end == -1:
                i += 1
                continue
            chord = "".join(c for c in text[i + 1 : end] if c in VP_KEYS)
            if chord:
                events.append((t, chord))
                t += sec_per_step * 1.1
            i = end + 1
        elif ch == "{":
            end = text.find("}", i + 1)
            if end == -1:
                i += 1
                continue
            grp = [c for c in text[i + 1 : end] if c in VP_KEYS]
            arp_step = max(0.035, sec_per_step * 0.4)
            for c in grp:
                events.append((t, c))
                t += arp_step
            i = end + 1
        elif ch == "|":
            t += sec_per_step * 1.6
            i += 1
        elif ch in (" ", "\t", "\r", "\n"):
            t += sec_per_step * 0.85
            i += 1
        elif ch in ("-", "."):
            t += sec_per_step * 0.5
            i += 1
        elif ch in VP_KEYS:
            events.append((t, ch))
            t += sec_per_step
            i += 1
        else:
            i += 1

    return events


# =========================================================
# Pure-Python Standard MIDI File (.mid) Format 0/1 Parser
# =========================================================
def _read_vlq(data: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    n = len(data)
    while pos < n:
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_midi_bytes(data: bytes, chord_window_ms: float = 18.0) -> List[PianoEvent]:
    """Parse SMF Format 0/1 MIDI bytes into sorted (time_sec, vp_keys) events."""
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("File bukan format MIDI standar (.mid).")
    hdr_len = struct.unpack(">I", data[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("MIDI SMPTE timecode belum didukung; gunakan PPQ standar.")
    tpq = max(1, division)

    pos = 8 + hdr_len
    raw_notes: List[Tuple[int, int]] = []  # (abs_tick, midi_note)
    tempo_changes: List[Tuple[int, int]] = [(0, 500000)]  # (abs_tick, usec_per_beat)

    for _ in range(n_tracks):
        if pos + 8 > len(data) or data[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        trk_start = pos + 8
        trk_end = min(len(data), trk_start + trk_len)
        p = trk_start
        abs_tick = 0
        running_status = 0

        while p < trk_end:
            delta, p = _read_vlq(data, p)
            abs_tick += delta
            if p >= trk_end:
                break
            b = data[p]
            if b >= 0x80:
                status = b
                p += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:  # Meta event
                if p >= trk_end:
                    break
                meta_type = data[p]
                p += 1
                meta_len, p = _read_vlq(data, p)
                meta_data = data[p : p + meta_len]
                p += meta_len
                if meta_type == 0x51 and len(meta_data) == 3:
                    usec = (meta_data[0] << 16) | (meta_data[1] << 8) | meta_data[2]
                    tempo_changes.append((abs_tick, max(100000, usec)))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):  # SysEx
                sys_len, p = _read_vlq(data, p)
                p += sys_len
            else:
                msg_type = status & 0xF0
                if msg_type in (0xC0, 0xD0):
                    p += 1
                else:
                    if p + 2 > trk_end:
                        break
                    d1 = data[p]
                    d2 = data[p + 1]
                    p += 2
                    if msg_type == 0x90 and d2 > 0:
                        raw_notes.append((abs_tick, d1))

        pos = trk_end

    if not raw_notes:
        raise ValueError("Tidak ada not piano ditemukan di file MIDI tersebut.")

    # Sort tempo changes and deduplicate same tick (keep latest)
    tempo_changes.sort(key=lambda x: x[0])
    merged_tempos: List[Tuple[int, int]] = []
    for tk, us in tempo_changes:
        if merged_tempos and merged_tempos[-1][0] == tk:
            merged_tempos[-1] = (tk, us)
        else:
            merged_tempos.append((tk, us))

    def _tick_to_sec(target_tick: int) -> float:
        elapsed = 0.0
        cur_tick = 0
        cur_us = merged_tempos[0][1]
        for tk, us in merged_tempos[1:]:
            if tk >= target_tick:
                break
            elapsed += (tk - cur_tick) * (cur_us / 1_000_000.0) / tpq
            cur_tick = tk
            cur_us = us
        elapsed += (target_tick - cur_tick) * (cur_us / 1_000_000.0) / tpq
        return elapsed

    timed = sorted((_tick_to_sec(tk), midi_to_vp_key(note)) for tk, note in raw_notes)
    base_t = timed[0][0]
    timed = [(t - base_t, k) for t, k in timed]

    # Group nearly simultaneous notes into chords
    win = chord_window_ms / 1000.0
    events: List[PianoEvent] = []
    cur_t = timed[0][0]
    cur_keys: List[str] = [timed[0][1]]
    for t, k in timed[1:]:
        if t - cur_t <= win:
            if k not in cur_keys:
                cur_keys.append(k)
        else:
            events.append((cur_t, "".join(cur_keys)))
            cur_t = t
            cur_keys = [k]
    events.append((cur_t, "".join(cur_keys)))
    return events


def parse_midi_file(path: str) -> List[PianoEvent]:
    p = Path(path.strip().strip('"').strip("'"))
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"File MIDI tidak ditemukan: {p}")
    return parse_midi_bytes(p.read_bytes())


# =========================================================
# Background Thread-Safe Roblox Piano Player
# =========================================================
class RobloxPianoPlayer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.playing = False
        self.current_title = ""
        self.progress = 0.0
        self.total_duration = 0.0
        self.speed = 1.0
        self.last_message = "Siap bermain di Roblox Virtual Piano (tekan F8 kapan saja untuk berhenti)."

    def list_songs(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for sid, meta in BUILTIN_SONGS.items():
            notes = meta["builder"]()
            events = compile_timed_song(notes, bpm=meta["bpm"])
            dur = round(events[-1][0] + 0.5, 1) if events else 0.0
            out.append(
                {
                    "id": sid,
                    "title": meta["title"],
                    "bpm": meta["bpm"],
                    "duration_sec": dur,
                    "event_count": len(events),
                }
            )
        return out

    def status(self) -> Dict[str, Any]:
        return {
            "playing": self.playing,
            "title": self.current_title,
            "progress": round(self.progress, 3),
            "duration_sec": round(self.total_duration, 1),
            "speed": self.speed,
            "roblox_detected": bool(find_roblox_hwnd()),
            "message": self.last_message,
        }

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            was_playing = self.playing
            self._stop_event.set()
            self.playing = False
            self.last_message = "Permainan piano dihentikan." if was_playing else "Tidak ada lagu yang sedang dimainkan."
        release_shift()
        return {"ok": True, "was_playing": was_playing, "message": self.last_message}

    def _start_events(
        self,
        events: List[PianoEvent],
        title: str,
        speed: float = 1.0,
        countdown: float = 2.5,
        auto_focus: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        if not events:
            return {"ok": False, "error": "Tidak ada not untuk dimainkan."}
        sp = max(0.4, min(2.2, float(speed or 1.0)))
        scaled = [(t / sp, k) for t, k in events]
        total_dur = scaled[-1][0] + 0.3

        if dry_run:
            return {
                "ok": True,
                "dry_run": True,
                "title": title,
                "event_count": len(scaled),
                "duration_sec": round(total_dur, 2),
                "speed": sp,
            }

        # Stop any previous playback first
        self.stop()
        with self._lock:
            self._stop_event = threading.Event()
            stop_ev = self._stop_event
            self.playing = True
            self.current_title = title
            self.progress = 0.0
            self.total_duration = total_dur
            self.speed = sp
            self.last_message = f"Menyiapkan '{title}' (mulai dalam {countdown:.1f} detik, tekan F8 untuk stop)..."

        def _worker() -> None:
            focused = False
            try:
                if auto_focus:
                    focused = focus_roblox_window()
                cd = max(0.0, float(countdown))
                cd_end = time.monotonic() + cd
                while time.monotonic() < cd_end:
                    if stop_ev.is_set() or is_f8_pressed():
                        stop_ev.set()
                        break
                    time.sleep(0.025)

                if not stop_ev.is_set():
                    with self._lock:
                        self.last_message = (
                            f"Memainkan '{title}' di Roblox... (tekan F8 untuk stop)"
                            if focused
                            else f"Memainkan '{title}'... pastikan jendela piano Roblox aktif (F8 untuk stop)"
                        )
                    start_t = time.monotonic()
                    for ev_t, keys in scaled:
                        while True:
                            if stop_ev.is_set() or is_f8_pressed():
                                stop_ev.set()
                                break
                            rem = (start_t + ev_t) - time.monotonic()
                            if rem <= 0.002:
                                break
                            time.sleep(min(0.015, rem))
                        if stop_ev.is_set():
                            break
                        send_chord(keys, hold_ms=24)
                        with self._lock:
                            self.progress = min(1.0, ev_t / max(0.1, total_dur))

                with self._lock:
                    if stop_ev.is_set():
                        self.last_message = f"'{title}' dihentikan."
                    else:
                        self.progress = 1.0
                        self.last_message = f"Selesai memainkan '{title}'."
            except Exception as exc:
                with self._lock:
                    self.last_message = f"Gagal memainkan piano: {str(exc)[:120]}"
            finally:
                release_shift()
                with self._lock:
                    if self._stop_event is stop_ev:
                        self.playing = False

        th = threading.Thread(target=_worker, daemon=True, name="AkenoRobloxPiano")
        self._thread = th
        th.start()

        roblox_found = bool(find_roblox_hwnd())
        hint = "jendela Roblox terdeteksi & difokuskan" if roblox_found else "klik jendela piano Roblox sekarang sebelum hitungan mundur habis"
        return {
            "ok": True,
            "title": title,
            "duration_sec": round(total_dur, 1),
            "event_count": len(scaled),
            "speed": sp,
            "roblox_detected": roblox_found,
            "message": f"Memulai '{title}' dalam {countdown:.1f} detik ({hint}). Tekan F8 kapan saja untuk berhenti.",
        }

    def play_song(
        self,
        query: str,
        speed: float = 1.0,
        countdown: float = 2.5,
        auto_focus: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        sid = resolve_song_id(query)
        if not sid:
            titles = ", ".join(m["title"] for m in BUILTIN_SONGS.values())
            return {"ok": False, "error": f"Lagu '{query}' belum ada. Lagu bawaan: {titles}."}
        meta = BUILTIN_SONGS[sid]
        events = compile_timed_song(meta["builder"](), bpm=meta["bpm"])
        return self._start_events(events, meta["title"], speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)

    def play_sheet(
        self,
        sheet: str,
        bpm: float = 120.0,
        speed: float = 1.0,
        countdown: float = 2.5,
        auto_focus: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        events = parse_vp_sheet(sheet, bpm=bpm)
        if not events:
            return {"ok": False, "error": "Notasi Virtual Piano tidak valid atau kosong."}
        return self._start_events(events, "Custom VP Sheet", speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)

    def play_midi(
        self,
        midi_path: str,
        speed: float = 1.0,
        countdown: float = 2.5,
        auto_focus: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        try:
            events = parse_midi_file(midi_path)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        title = Path(midi_path.strip().strip('"').strip("'")).stem
        return self._start_events(events, f"MIDI: {title}", speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)

    def play_auto(
        self,
        song_or_sheet: str,
        mode: str = "auto",
        bpm: float = 120.0,
        speed: float = 1.0,
        countdown: float = 2.5,
        auto_focus: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        val = (song_or_sheet or "").strip()
        md = (mode or "auto").strip().lower()
        if not val:
            return self.play_song("fur_elise", speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)
        if md == "midi" or (md == "auto" and val.lower().endswith((".mid", ".midi"))):
            return self.play_midi(val, speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)
        if md == "sheet" or (md == "auto" and ("[" in val or "{" in val or "|" in val)):
            return self.play_sheet(val, bpm=bpm, speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)
        # Try built-in song match first
        res = self.play_song(val, speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)
        if res.get("ok"):
            return res
        # Fallback: if the text looks like VP keys (no long Indonesian words)
        if md == "auto" and re.fullmatch(r"[1!2@34$5%6^78*9(0a-zA-Z\s\|\-\.\[\]\{\}]+", val) and len(val) >= 6:
            sheet_res = self.play_sheet(val, bpm=bpm, speed=speed, countdown=countdown, auto_focus=auto_focus, dry_run=dry_run)
            if sheet_res.get("ok"):
                return sheet_res
        return res


_player: Optional[RobloxPianoPlayer] = None


def get_piano_player() -> RobloxPianoPlayer:
    global _player
    if _player is None:
        _player = RobloxPianoPlayer()
    return _player
