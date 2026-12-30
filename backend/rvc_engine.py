"""Real-time GPU RVC v2 voice conversion engine (zero fairseq dependency).

Pipeline:
    Input MP3 -> 16kHz mono float32 (via bundled imageio-ffmpeg)
              -> ContentVec 768-dim (transformers HubertModel)
              -> FAISS .index retrieval blending (with consonant protection)
              -> FCPE pitch F0 extraction (torchfcpe) + semitone shift
              -> SynthesizerTrnMs768NSFsid (48kHz waveform on RTX GPU)
              -> 192kbps MP3 output (via bundled imageio-ffmpeg)
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
RVC_MODELS_DIR = ROOT_DIR / "assets" / "rvc_models"
SHARED_ONNX_DIR = RVC_MODELS_DIR / "_onnx_shared"
_cuda_dlls_registered = False


def _register_cuda_dlls() -> None:
    """Register bundled CUDA 12 / cuDNN 9 DLL directories WITHOUT importing torch."""
    global _cuda_dlls_registered
    if _cuda_dlls_registered or os.name != "nt":
        return
    sp = Path(sys.prefix) / "Lib" / "site-packages"
    candidates = [sp / "torch" / "lib"]
    nvidia_dir = sp / "nvidia"
    if nvidia_dir.exists():
        for b in nvidia_dir.glob("*/bin"):
            candidates.append(b)
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    added_path = False
    for d in candidates:
        if d.exists():
            ds = str(d)
            if ds not in path_parts:
                path_parts.insert(0, ds)
                added_path = True
            try:
                os.add_dll_directory(ds)
            except Exception:
                pass
    if added_path:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    _cuda_dlls_registered = True


def _extract_fcpe_mel_np(wav_16k: np.ndarray, tables: Dict[str, Any]) -> np.ndarray:
    """Pure-NumPy mel extractor matching torchfcpe MelModule exactly."""
    n_fft = int(tables["n_fft"])
    win_size = int(tables["win_size"])
    hop_size = int(tables["hop_size"])
    clip_val = float(tables["clip_val"])
    mel_basis = tables["mel_basis"].astype(np.float32)
    hann_window = tables["hann_window"].astype(np.float32)

    y = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    pad_left = (win_size - hop_size) // 2
    pad_right = max((win_size - hop_size + 1) // 2, win_size - len(y) - pad_left)
    mode = "reflect" if pad_right < len(y) else "constant"
    y_pad = np.pad(y, (pad_left, pad_right), mode=mode)

    frames = np.lib.stride_tricks.sliding_window_view(y_pad, window_shape=win_size)[::hop_size]
    if frames.shape[0] == 0:
        frames = np.zeros((1, win_size), dtype=np.float32)
    windowed = frames * hann_window[None, :]
    spec_c = np.fft.rfft(windowed, n=n_fft, axis=-1)
    mag = np.sqrt(spec_c.real ** 2 + spec_c.imag ** 2 + 1e-9).astype(np.float32)
    mel = mag @ mel_basis.T
    mel = np.log(np.clip(mel, a_min=clip_val, a_max=None)).astype(np.float32)

    n_frames = int(len(y) // hop_size) + 1
    if n_frames > mel.shape[0]:
        pad_n = n_frames - mel.shape[0]
        mel = np.concatenate([mel, np.repeat(mel[-1:, :], pad_n, axis=0)], axis=0)
    elif n_frames < mel.shape[0]:
        mel = mel[:n_frames, :]
    return mel[None, :, :]


def _decode_fcpe_latent_to_f0_np(
    latent: np.ndarray,
    cent_table: np.ndarray,
    target_len: int,
    threshold: float = 0.006,
    f0_min: float = 50.0,
    f0_max: float = 1100.0,
) -> np.ndarray:
    """Pure-NumPy local_argmax decoder matching torchfcpe CFNaiveMelPE exactly."""
    y = np.asarray(latent[0], dtype=np.float32)
    out_dims = y.shape[-1]
    max_idx = np.argmax(y, axis=-1)
    conf = y[np.arange(y.shape[0]), max_idx]
    offsets = np.arange(9, dtype=np.int64) - 4
    idx = np.clip(max_idx[:, None] + offsets[None, :], 0, out_dims - 1)
    ci_l = cent_table[idx]
    y_l = np.take_along_axis(y, idx, axis=-1)
    denom = np.maximum(np.sum(y_l, axis=-1), 1e-12)
    cents = np.sum(ci_l * y_l, axis=-1) / denom
    f0 = 10.0 * (2.0 ** (cents / 1200.0))
    f0[conf <= threshold] = 0.0
    f0[f0 < f0_min] = 0.0
    f0[f0 > f0_max] = f0_max
    f0 = f0.astype(np.float32)
    if target_len > 0 and len(f0) != target_len:
        if len(f0) == 0:
            return np.zeros(target_len, dtype=np.float32)
        src_x = np.linspace(0.0, 1.0, len(f0))
        dst_x = np.linspace(0.0, 1.0, target_len)
        f0 = np.interp(dst_x, src_x, f0).astype(np.float32)
    return f0


def _get_memory_usage_mb() -> tuple[float, float]:
    """Return (ram_mb, vram_mb) WITHOUT importing torch if it isn't already loaded."""
    ram_mb = 0.0
    try:
        import psutil

        ram_mb = float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        if os.name == "nt":
            try:
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                k32 = ctypes.windll.kernel32
                k32.GetCurrentProcess.restype = wintypes.HANDLE
                handle = k32.GetCurrentProcess()
                psapi = ctypes.windll.psapi
                psapi.GetProcessMemoryInfo.argtypes = [
                    wintypes.HANDLE,
                    ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                    wintypes.DWORD,
                ]
                psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
                if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                    ram_mb = float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
            except Exception:
                ram_mb = 0.0

    vram_mb = 0.0
    if "torch" in sys.modules:
        try:
            t = sys.modules["torch"]
            if t.cuda.is_available():
                vram_mb = float(t.cuda.memory_allocated()) / (1024.0 * 1024.0)
        except Exception:
            vram_mb = 0.0

    return ram_mb, vram_mb


def _trim_process_memory() -> None:
    """Release Python GC objects, PyTorch CUDA allocator cache, and Windows working set."""
    gc.collect()
    if "torch" in sys.modules:
        try:
            t = sys.modules["torch"]
            if t.cuda.is_available():
                t.cuda.empty_cache()
                t.cuda.ipc_collect()
        except Exception:
            pass
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetProcessWorkingSetSize(-1, -1, -1)
        except Exception:
            pass


def _get_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _decode_mp3_to_16k_float(mp3_bytes: bytes) -> np.ndarray:
    # Fast native WAV decode & polyphase resample (skips FFmpeg spawn for Gemini 3.1 WAV output)
    if len(mp3_bytes) >= 44 and mp3_bytes[:4] == b"RIFF" and mp3_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(mp3_bytes), "rb") as wf:
                sampwidth = wf.getsampwidth()
                nchannels = wf.getnchannels()
                sr = wf.getframerate()
                nframes = wf.getnframes()
                if sampwidth == 2 and nchannels in (1, 2) and nframes > 0 and sr > 0:
                    raw = wf.readframes(nframes)
                    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if nchannels == 2:
                        samples = samples.reshape(-1, 2).mean(axis=1)
                    if sr != 16000:
                        from scipy.signal import resample_poly

                        g = math.gcd(16000, sr)
                        samples = resample_poly(samples, 16000 // g, sr // g)
                    return np.ascontiguousarray(samples, dtype=np.float32)
        except Exception:
            pass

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
            "-sample_fmt",
            "s16",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=mp3_bytes,
        capture_output=True,
        timeout=25,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"FFmpeg decode gagal: {proc.stderr.decode('utf-8', 'replace')[:200]}")
    with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _encode_float_to_mp3(audio: np.ndarray, sr: int = 48000, bitrate: str = "192k") -> bytes:
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    # Remove any tiny DC offset and normalize cleanly up to crisp broadcast level
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        gain = min(3.0, 0.88 / peak)
        audio = audio * gain
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    proc = subprocess.run(
        [
            _get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-af",
            "highpass=f=80,equalizer=f=240:t=q:w=1.2:g=1.8,equalizer=f=2600:t=q:w=1.5:g=-1.2,treble=g=2.0:f=7500,acompressor=threshold=-20dB:ratio=2.1:attack=14:release=150:makeup=1.6,aecho=0.92:0.94:11:0.045,alimiter=limit=0.94",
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
        input=wav_buf.getvalue(),
        capture_output=True,
        timeout=25,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"FFmpeg encode gagal: {proc.stderr.decode('utf-8', 'replace')[:200]}")
    return proc.stdout


def _sculpt_human_f0(
    f0: np.ndarray,
    emotion: str = "neutral",
    is_question: bool = False,
    is_exclaim: bool = False,
    expressive: bool = True,
    personality_mode: str = "onee_san",
) -> np.ndarray:
    """Sculpt natural, melodic, expressive human intonation on voiced F0 frames (100Hz hop)."""
    out = np.array(f0, dtype=np.float32, copy=True)
    voiced_idx = np.where(out > 0.0)[0]
    if len(voiced_idx) < 10:
        return out

    # 1. Smooth tiny metallic FCPE pitch glitches with 3-frame median per voiced island
    n = len(out)
    # Build voiced segments grouped when separated by < 18 unvoiced frames (180ms)
    phrases: List[Tuple[int, int]] = []
    gap_limit = 18
    p_start = int(voiced_idx[0])
    p_end = p_start
    for idx in voiced_idx[1:]:
        idx_i = int(idx)
        if idx_i - p_end <= gap_limit:
            p_end = idx_i
        else:
            phrases.append((p_start, p_end))
            p_start = idx_i
            p_end = idx_i
    phrases.append((p_start, p_end))

    # Median smooth contiguous voiced runs >= 3 frames
    run_start = int(voiced_idx[0])
    run_prev = run_start
    runs: List[Tuple[int, int]] = []
    for idx in voiced_idx[1:]:
        idx_i = int(idx)
        if idx_i == run_prev + 1:
            run_prev = idx_i
        else:
            runs.append((run_start, run_prev))
            run_start = idx_i
            run_prev = idx_i
    runs.append((run_start, run_prev))

    for rs, re_ in runs:
        if re_ - rs + 1 >= 3:
            seg = out[rs : re_ + 1]
            padded = np.pad(seg, (1, 1), mode="edge")
            out[rs : re_ + 1] = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]], axis=0), axis=0)

    if not expressive:
        return np.where(out > 0.0, np.clip(out, 55.0, 1050.0), 0.0).astype(np.float32)

    emo = (emotion or "neutral").strip().lower()
    pm = (personality_mode or "onee_san").strip().lower()
    if emo in ("angry", "blush_counter", "blush_nervous", "surprised", "blush_surprised"):
        exp_factor = 1.44
    elif emo in ("happy", "blush_happy", "wink", "wave", "love", "blush_bashful"):
        exp_factor = 1.40
    elif emo in ("sad", "blush_embarrassed"):
        exp_factor = 1.22
    elif emo in ("shy", "blush_avert", "blush_red", "blush_curt", "sultry", "thinking"):
        exp_factor = 1.34
    else:
        exp_factor = 1.36

    emo_shift_st = {
        "surprised": 1.20,
        "blush_surprised": 1.20,
        "happy": 1.10,
        "blush_happy": 1.00,
        "blush_counter": 0.95,
        "angry": 0.95,
        "blush_nervous": 0.90,
        "wave": 0.65,
        "wink": 0.65,
        "blush_bashful": 0.55,
        "blush_red": 0.55,
        "shy": 0.55,
        "love": 0.50,
        "blush_avert": 0.40,
        "blush_curt": 0.40,
        "sultry": -0.30,
        "thinking": -0.35,
        "blush_embarrassed": -0.35,
        "sad": -0.75,
    }.get(emo, 0.0)

    if pm == "tsundere":
        exp_factor += 0.08
        emo_shift_st += 0.30

    # 2. Per-phrase dynamic anime seiyuu pitch expansion + melodic contour + cadence alternation
    ln2_12 = float(np.log(2.0) / 12.0)
    for p_idx, (ps, pe) in enumerate(phrases):
        mask = out[ps : pe + 1] > 0.0
        local_pos = np.where(mask)[0]
        if len(local_pos) < 5:
            continue
        p_vals = out[ps : pe + 1][local_pos]
        log_v = np.log(np.maximum(p_vals, 50.0))
        med_log = float(np.median(log_v))
        delta_st = (log_v - med_log) / ln2_12
        # Expand anime expressiveness and soft-clamp at +-7.5 semitones via tanh
        expanded_st = 7.5 * np.tanh((delta_st * exp_factor) / 7.5)

        # Normalized phrase progress [0..1]
        span = max(1, pe - ps)
        u = local_pos.astype(np.float32) / float(span)

        # Crisp onset arch (+0.65 st around u=0.14) + secondary mid-phrase anime lilt (+0.42 st around u=0.54)
        arc_st = (
            0.65 * np.exp(-((u - 0.14) / 0.18) ** 2)
            + 0.42 * np.exp(-((u - 0.54) / 0.20) ** 2)
        )
        # Phrase-to-phrase cadence alternation so multi-phrase lines sing naturally
        phrase_alt_st = (0.55 if (p_idx % 2 == 0) else -0.35) if len(phrases) > 1 else 0.0

        is_last = p_idx == len(phrases) - 1
        tail_st = np.zeros_like(u)
        if is_last and is_question:
            # Clear rising anime question lift (+1.85 st over end of phrase)
            rise_frames = min(24.0, max(8.0, float(span) * 0.42))
            dist_from_end = (float(span) - local_pos.astype(np.float32))
            q_ramp = np.clip(1.0 - dist_from_end / rise_frames, 0.0, 1.0)
            tail_st = 1.85 * (q_ramp * q_ramp)
        elif is_last and is_exclaim:
            # Bright lively anime lift at end of exclamation (+0.85 st)
            tail_st = 0.85 * np.clip((u - 0.55) / 0.45, 0.0, 1.0)
        else:
            # Warm gentle declination toward statement end (-0.75 st)
            tail_st = -0.75 * np.clip((u - 0.65) / 0.35, 0.0, 1.0)

        total_log = med_log + (expanded_st + arc_st + phrase_alt_st + tail_st + emo_shift_st) * ln2_12
        out[ps : pe + 1][mask] = np.clip(np.exp(total_log), 55.0, 1050.0).astype(np.float32)

    # 3. Organic sustained-vowel warmth (5.4Hz, +-0.16 st faded in after 120ms)
    for rs, re_ in runs:
        run_len = re_ - rs + 1
        if run_len >= 20:
            idx_arr = np.arange(run_len, dtype=np.float32)
            # Fade in after 12 frames (120ms) over next 8 frames
            env = np.clip((idx_arr - 12.0) / 8.0, 0.0, 1.0)
            vib_st = 0.16 * env * np.sin(2.0 * np.pi * 5.4 * (idx_arr * 0.01))
            out[rs : re_ + 1] = np.clip(out[rs : re_ + 1] * (2.0 ** (vib_st / 12.0)), 55.0, 1050.0).astype(np.float32)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _f0_to_coarse(f0: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    voiced = f0_mel > 0
    f0_mel[voiced] = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64)


class RVCVoiceConverter:
    def __init__(self, model_name: str = "akeno"):
        self.model_name = model_name
        self._lock = threading.Lock()
        self.loaded = False
        self.device = "cpu"
        self.backend = "none"  # "onnx" | "pytorch" | "none"
        self.tgt_sr = 48000
        self.net_g = None
        self.hubert = None
        self.fcpe = None
        self.ort_hubert = None
        self.ort_fcpe = None
        self.ort_net_g = None
        self.fcpe_tables: Optional[Dict[str, Any]] = None
        self.index = None
        self.big_npy = None
        self.last_error = ""
        self._prewarmed = False
        self.last_used_at: float = 0.0
        self._cuda_cache: Optional[bool] = None
        self._gpu_name_cache: str = ""

    def _find_onnx_files(self) -> Optional[Dict[str, Path]]:
        contentvec = SHARED_ONNX_DIR / "contentvec.onnx"
        fcpe = SHARED_ONNX_DIR / "fcpe.onnx"
        tables = SHARED_ONNX_DIR / "fcpe_tables.npz"
        onnx_dir = RVC_MODELS_DIR / self.model_name / "onnx"
        if not (contentvec.exists() and fcpe.exists() and tables.exists() and onnx_dir.exists()):
            return None
        model_files = sorted(onnx_dir.glob("*.onnx"))
        if not model_files:
            return None
        meta = onnx_dir / "meta.json"
        return {
            "contentvec": contentvec,
            "fcpe": fcpe,
            "tables": tables,
            "net_g": model_files[0],
            "meta": meta,
        }

    def _load_onnx_locked(self, files: Dict[str, Path], idx_path: Optional[Path]) -> None:
        use_cuda = os.environ.get("AKENO_ONNX_CUDA", "0").strip() == "1"
        if use_cuda:
            _register_cuda_dlls()
        import faiss
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = False
        opts.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 4)))
        opts.inter_op_num_threads = 1

        if use_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                    },
                ),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        self.ort_hubert = ort.InferenceSession(str(files["contentvec"]), sess_options=opts, providers=providers)
        self.ort_fcpe = ort.InferenceSession(str(files["fcpe"]), sess_options=opts, providers=providers)
        self.ort_net_g = ort.InferenceSession(str(files["net_g"]), sess_options=opts, providers=providers)

        with np.load(str(files["tables"])) as npz:
            self.fcpe_tables = {k: npz[k].copy() for k in npz.files}

        if files["meta"].exists():
            try:
                meta = json.loads(files["meta"].read_text(encoding="utf-8"))
                self.tgt_sr = int(meta.get("tgt_sr", 48000))
            except Exception:
                self.tgt_sr = 48000
        else:
            self.tgt_sr = 48000

        if idx_path and idx_path.exists():
            self.index = faiss.read_index(str(idx_path))
            self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)

        active_provs = self.ort_net_g.get_providers()
        self.device = "cuda" if "CUDAExecutionProvider" in active_provs else "cpu"
        self._cuda_cache = self.device == "cuda"
        self.backend = "onnx"
        self.loaded = True
        self.last_error = ""
        self.last_used_at = time.monotonic()

    def _find_model_files(self) -> tuple[Optional[Path], Optional[Path]]:
        folder = RVC_MODELS_DIR / self.model_name
        if not folder.exists():
            return None, None
        pth_files = sorted(folder.glob("*.pth"))
        idx_files = sorted(folder.glob("*.index"))
        return (pth_files[0] if pth_files else None), (idx_files[0] if idx_files else None)

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            pth_path, idx_path = self._find_model_files()

            # Prefer zero-PyTorch ONNX Runtime backend when exported models exist
            onnx_files = self._find_onnx_files()
            if onnx_files is not None:
                try:
                    self._load_onnx_locked(onnx_files, idx_path)
                    return
                except Exception as exc:
                    self.ort_hubert = None
                    self.ort_fcpe = None
                    self.ort_net_g = None
                    self.fcpe_tables = None
                    self.backend = "none"
                    print(f"[RVC_ONNX_FALLBACK] {type(exc).__name__}: {str(exc)[:180]}", file=sys.stderr, flush=True)

            if not pth_path:
                raise FileNotFoundError(f"File model .pth tidak ditemukan di {RVC_MODELS_DIR / self.model_name}")

            import faiss
            import torch
            from transformers import HubertModel
            from torchfcpe import spawn_bundled_infer_model
            from rvc_v2_net import SynthesizerTrnMs768NSFsid

            self._cuda_cache = bool(torch.cuda.is_available())
            self._gpu_name_cache = torch.cuda.get_device_name(0) if self._cuda_cache else ""
            self.device = "cuda" if self._cuda_cache else "cpu"

            # 1. Load RVC v2 generator checkpoint
            ckpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
            cfg = list(ckpt["config"])
            self.tgt_sr = int(cfg[-1])
            weight = ckpt["weight"]
            n_spk = int(weight["emb_g.weight"].shape[0])
            cfg[-3] = n_spk

            net = SynthesizerTrnMs768NSFsid(*cfg)
            # Strip enc_q keys (training-only posterior encoder not needed for inference)
            infer_weight = {k: v for k, v in weight.items() if not k.startswith("enc_q.")}
            net.load_state_dict(infer_weight, strict=True)
            del ckpt, weight, infer_weight
            gc.collect()
            net.eval()
            net.remove_weight_norm()
            self.net_g = net.to(self.device)

            # 2. Load ContentVec 768-dim encoder via transformers (zero fairseq!)
            try:
                self.hubert = (
                    HubertModel.from_pretrained("lengyue233/content-vec-best", local_files_only=True)
                    .to(self.device)
                    .eval()
                )
            except Exception:
                self.hubert = (
                    HubertModel.from_pretrained("lengyue233/content-vec-best")
                    .to(self.device)
                    .eval()
                )

            # 3. Load bundled FCPE pitch extractor
            self.fcpe = spawn_bundled_infer_model(device=self.device)

            # 4. Load FAISS index for timbre/accent fidelity
            if idx_path and idx_path.exists():
                self.index = faiss.read_index(str(idx_path))
                self.big_npy = self.index.reconstruct_n(0, self.index.ntotal)

            self.backend = "pytorch"
            self.loaded = True
            self.last_error = ""
            self.last_used_at = time.monotonic()

    def prewarm(self) -> float:
        """Warm up RVC model weights & GPU kernels with a short dummy pass."""
        t0 = time.perf_counter()
        self.ensure_loaded()
        if self._prewarmed:
            return 0.0
        dummy = np.zeros(4800, dtype=np.float32)  # 0.3s @ 16kHz
        if self.backend == "onnx":
            with self._lock:
                feats = self.ort_hubert.run(["feats"], {"wav": dummy[None, :]})[0].astype(np.float32)
                feats = np.repeat(feats, 2, axis=1)
                mel = _extract_fcpe_mel_np(dummy, self.fcpe_tables)
                latent = self.ort_fcpe.run(["latent"], {"mel": mel})[0]
                f0 = _decode_fcpe_latent_to_f0_np(latent, self.fcpe_tables["cent_table"], target_len=feats.shape[1])
                p_len = min(feats.shape[1], f0.shape[0])
                feats = np.ascontiguousarray(feats[:, :p_len, :], dtype=np.float32)
                f0 = f0[:p_len]
                pitch = _f0_to_coarse(f0)[None, :]
                pitchf = f0[None, :].astype(np.float32)
                phone_lengths = np.array([p_len], dtype=np.int64)
                sid = np.array([0], dtype=np.int64)
                _ = self.ort_net_g.run(
                    ["audio"],
                    {
                        "phone": feats,
                        "phone_lengths": phone_lengths,
                        "pitch": pitch,
                        "pitchf": pitchf,
                        "sid": sid,
                    },
                )
            self._prewarmed = True
            self.last_used_at = time.monotonic()
            return time.perf_counter() - t0

        import torch
        import torch.nn.functional as F

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if self.device == "cuda"
            else contextlib.nullcontext()
        )
        with self._lock, torch.inference_mode():
            wav_t = torch.from_numpy(dummy).unsqueeze(0).to(self.device)
            with amp_ctx:
                feats = self.hubert(wav_t).last_hidden_state
            feats = feats.float()
            feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1)
            f0_t = self.fcpe.infer(
                wav_t.unsqueeze(-1),
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=50,
                f0_max=1100,
                interp_uv=False,
                output_interp_target_length=feats.shape[1],
            )
            f0 = f0_t.squeeze().float().cpu().numpy()
            if f0.ndim == 0:
                f0 = np.full(feats.shape[1], float(f0), dtype=np.float32)
            p_len = min(feats.shape[1], f0.shape[0])
            feats = feats[:, :p_len, :]
            f0 = f0[:p_len]
            pitch = torch.from_numpy(_f0_to_coarse(f0)).unsqueeze(0).to(self.device)
            pitchf = torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(self.device)
            phone_lengths = torch.tensor([p_len], dtype=torch.long, device=self.device)
            sid = torch.tensor([0], dtype=torch.long, device=self.device)
            _ = self.net_g.infer(feats.float(), phone_lengths, pitch, pitchf.float(), sid)
            if self.device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        self._prewarmed = True
        self.last_used_at = time.monotonic()
        return time.perf_counter() - t0

    def _convert_onnx(
        self,
        wav: np.ndarray,
        pitch_shift: int,
        index_rate: float,
        protect: float,
        speech_lang: str,
        emotion: str,
        is_question: bool,
        is_exclaim: bool,
        expressive: bool,
        personality_mode: str,
    ) -> np.ndarray:
        with self._lock:
            feats = self.ort_hubert.run(["feats"], {"wav": wav[None, :].astype(np.float32)})[0].astype(np.float32)
            feats0 = feats.copy()

            lang = (speech_lang or "id").strip().lower()[:2]
            raw_idx = max(0.0, min(1.0, float(index_rate)))
            if raw_idx > 0.0:
                if lang == "id":
                    eff_index = min(raw_idx, 0.25)
                elif lang == "ja":
                    eff_index = min(raw_idx, 0.30)
                elif lang == "en":
                    eff_index = max(raw_idx, 0.40)
                else:
                    eff_index = raw_idx
            else:
                eff_index = 0.0

            if self.index is not None and self.big_npy is not None and eff_index > 0.0:
                npy = np.ascontiguousarray(feats[0], dtype=np.float32)
                score, ix = self.index.search(npy, k=8)
                weight = np.square(1.0 / np.maximum(score, 1e-6))
                weight /= np.sum(weight, axis=1, keepdims=True)
                npy_retrieved = np.sum(self.big_npy[ix] * np.expand_dims(weight, axis=2), axis=1).astype(np.float32)
                feats = npy_retrieved[None, :, :] * eff_index + feats * (1.0 - eff_index)

            feats = np.repeat(feats, 2, axis=1)
            feats0 = np.repeat(feats0, 2, axis=1)

            mel = _extract_fcpe_mel_np(wav, self.fcpe_tables)
            latent = self.ort_fcpe.run(["latent"], {"mel": mel})[0]
            f0 = _decode_fcpe_latent_to_f0_np(
                latent,
                self.fcpe_tables["cent_table"],
                target_len=feats.shape[1],
                threshold=0.006,
                f0_min=50.0,
                f0_max=1100.0,
            )
            f0 = _sculpt_human_f0(
                f0,
                emotion=emotion,
                is_question=is_question,
                is_exclaim=is_exclaim,
                expressive=expressive,
                personality_mode=personality_mode,
            )
            if pitch_shift != 0:
                f0 = f0 * (2.0 ** (float(pitch_shift) / 12.0))

            p_len = min(feats.shape[1], f0.shape[0])
            feats = feats[:, :p_len, :]
            feats0 = feats0[:, :p_len, :]
            f0 = f0[:p_len]

            pitch = _f0_to_coarse(f0)[None, :]
            pitchf = f0[None, :].astype(np.float32)

            if protect < 0.5:
                ff_mask = (pitchf < 1.0)[..., None].astype(np.float32)
                feats = feats * (1.0 - ff_mask) + (feats0 * protect + feats * (1.0 - protect)) * ff_mask

            feats = np.ascontiguousarray(feats, dtype=np.float32)
            phone_lengths = np.array([p_len], dtype=np.int64)
            sid = np.array([0], dtype=np.int64)
            audio_out = self.ort_net_g.run(
                ["audio"],
                {
                    "phone": feats,
                    "phone_lengths": phone_lengths,
                    "pitch": pitch,
                    "pitchf": pitchf,
                    "sid": sid,
                },
            )[0]
            return np.squeeze(audio_out).astype(np.float32)

    def convert_mp3_bytes(
        self,
        mp3_bytes: bytes,
        pitch_shift: int = 0,
        index_rate: float = 0.20,
        protect: float = 0.33,
        speech_lang: str = "id",
        emotion: str = "neutral",
        is_question: bool = False,
        is_exclaim: bool = False,
        expressive: bool = True,
        personality_mode: str = "onee_san",
    ) -> bytes:
        self.ensure_loaded()
        self.last_used_at = time.monotonic()
        audio_16k = _decode_mp3_to_16k_float(mp3_bytes)
        if len(audio_16k) < 1600:
            return mp3_bytes

        # Pad gently at ends (and ensure >= 4800 samples so MultiHeadAttention frames > window_size)
        pad = np.zeros(1600, dtype=np.float32)
        wav = np.concatenate([pad, audio_16k, pad])
        if len(wav) < 4800:
            wav = np.pad(wav, (0, 4800 - len(wav)), mode="constant")

        if self.backend == "onnx":
            out_np = self._convert_onnx(
                wav,
                pitch_shift=pitch_shift,
                index_rate=index_rate,
                protect=protect,
                speech_lang=speech_lang,
                emotion=emotion,
                is_question=is_question,
                is_exclaim=is_exclaim,
                expressive=expressive,
                personality_mode=personality_mode,
            )
            self.last_used_at = time.monotonic()
            trim = int(1600 * (self.tgt_sr / 16000))
            if len(out_np) > trim * 2 + 4800:
                out_np = out_np[trim:-trim]
            return _encode_float_to_mp3(out_np, sr=self.tgt_sr, bitrate="192k")

        import torch
        import torch.nn.functional as F

        with self._lock, torch.inference_mode():
            wav_t = torch.from_numpy(wav).unsqueeze(0).to(self.device)

            # 1. Extract 768-dim ContentVec features (50Hz) with FP16 autocast on CUDA
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.float16)
                if self.device == "cuda"
                else contextlib.nullcontext()
            )
            with amp_ctx:
                feats = self.hubert(wav_t).last_hidden_state  # (1, T_50, 768)
            feats = feats.float()

            # Save original features for consonant protection
            feats0 = feats.clone()

            # 2. Language-aware FAISS index retrieval blending
            lang = (speech_lang or "id").strip().lower()[:2]
            raw_idx = max(0.0, min(1.0, float(index_rate)))
            if raw_idx > 0.0:
                if lang == "id":
                    eff_index = min(raw_idx, 0.25)
                elif lang == "ja":
                    eff_index = min(raw_idx, 0.30)
                elif lang == "en":
                    eff_index = max(raw_idx, 0.40)
                else:
                    eff_index = raw_idx
            else:
                eff_index = 0.0

            if self.index is not None and self.big_npy is not None and eff_index > 0.0:
                npy = feats[0].float().cpu().numpy()
                score, ix = self.index.search(npy, k=8)
                weight = np.square(1.0 / np.maximum(score, 1e-6))
                weight /= np.sum(weight, axis=1, keepdims=True)
                npy_retrieved = np.sum(self.big_npy[ix] * np.expand_dims(weight, axis=2), axis=1).astype(np.float32)
                feats_ret = torch.from_numpy(npy_retrieved).unsqueeze(0).to(self.device, dtype=feats.dtype)
                feats = feats_ret * eff_index + feats * (1.0 - eff_index)

            # Upsample 50Hz -> 100Hz to align with 10ms hop F0
            feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1)
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1)

            # 3. Extract F0 with FCPE (100Hz / hop=160 at 16kHz)
            f0_t = self.fcpe.infer(
                wav_t.unsqueeze(-1),
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=50,
                f0_max=1100,
                interp_uv=False,
                output_interp_target_length=feats.shape[1],
            )
            f0 = f0_t.squeeze().float().cpu().numpy()
            if f0.ndim == 0:
                f0 = np.full(feats.shape[1], float(f0), dtype=np.float32)
            # Sculpt expressive human intonation (per-phrase dynamics, question rise, warmth)
            f0 = _sculpt_human_f0(
                f0,
                emotion=emotion,
                is_question=is_question,
                is_exclaim=is_exclaim,
                expressive=expressive,
                personality_mode=personality_mode,
            )

            # Apply semitone pitch shift on voiced frames
            if pitch_shift != 0:
                f0 = f0 * (2.0 ** (float(pitch_shift) / 12.0))

            p_len = min(feats.shape[1], f0.shape[0])
            feats = feats[:, :p_len, :]
            feats0 = feats0[:, :p_len, :]
            f0 = f0[:p_len]

            pitch = torch.from_numpy(_f0_to_coarse(f0)).unsqueeze(0).to(self.device)
            pitchf = torch.from_numpy(f0.astype(np.float32)).unsqueeze(0).to(self.device)

            # Consonant protection on unvoiced frames
            if protect < 0.5:
                ff_mask = (pitchf < 1.0).unsqueeze(-1).to(feats.dtype)
                feats = feats * (1.0 - ff_mask) + (feats0 * protect + feats * (1.0 - protect)) * ff_mask

            # 4. Synthesize 48kHz waveform on RTX GPU
            phone_lengths = torch.tensor([p_len], dtype=torch.long, device=self.device)
            sid = torch.tensor([0], dtype=torch.long, device=self.device)
            audio_out = self.net_g.infer(feats.float(), phone_lengths, pitch, pitchf.float(), sid)
            out_np = audio_out.squeeze().float().cpu().numpy()
            del wav_t, feats, feats0, f0_t, pitch, pitchf, phone_lengths, sid, audio_out
            if self.device == "cuda":
                torch.cuda.empty_cache()

        self.last_used_at = time.monotonic()

        # Trim padded edges proportionally (48kHz = 3x 16kHz)
        trim = int(1600 * (self.tgt_sr / 16000))
        if len(out_np) > trim * 2 + 4800:
            out_np = out_np[trim:-trim]

        return _encode_float_to_mp3(out_np, sr=self.tgt_sr, bitrate="192k")

    def unload(self) -> Dict[str, Any]:
        """Unload RVC/ContentVec/FCPE/FAISS models from RAM & VRAM."""
        with self._lock:
            was_loaded = self.loaded
            self.net_g = None
            self.hubert = None
            self.fcpe = None
            self.ort_hubert = None
            self.ort_fcpe = None
            self.ort_net_g = None
            self.fcpe_tables = None
            self.index = None
            self.big_npy = None
            self.backend = "none"
            self.loaded = False
            self._prewarmed = False
            self.last_used_at = 0.0
            _trim_process_memory()
            ram_mb, vram_mb = _get_memory_usage_mb()
            return {
                "ok": True,
                "was_loaded": was_loaded,
                "ram_mb": round(ram_mb, 1),
                "vram_mb": round(vram_mb, 1),
            }

    def status(self) -> Dict[str, Any]:
        pth_path, idx_path = self._find_model_files()
        cuda_ok: Optional[bool] = self._cuda_cache
        gpu_name = self._gpu_name_cache
        if "torch" in sys.modules:
            try:
                t = sys.modules["torch"]
                cuda_ok = bool(t.cuda.is_available())
                self._cuda_cache = cuda_ok
                if cuda_ok:
                    gpu_name = t.cuda.get_device_name(0)
                    self._gpu_name_cache = gpu_name
            except Exception:
                pass
        ram_mb, vram_mb = _get_memory_usage_mb()
        idle_sec = (
            round(max(0.0, time.monotonic() - self.last_used_at), 1)
            if (self.loaded and self.last_used_at > 0)
            else 0.0
        )
        onnx_ready = self._find_onnx_files() is not None
        active_backend = self.backend if self.loaded else ("onnx" if onnx_ready else "pytorch")
        return {
            "ok": bool(pth_path) or onnx_ready,
            "model_name": self.model_name,
            "pth_file": pth_path.name if pth_path else (f"{self.model_name}.onnx" if onnx_ready else ""),
            "index_file": idx_path.name if idx_path else "",
            "backend": active_backend,
            "onnx_ready": onnx_ready,
            "loaded": self.loaded,
            "device": self.device if self.loaded else ("cuda" if cuda_ok is True else ("cpu" if cuda_ok is False else "auto")),
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "sample_rate": self.tgt_sr,
            "ram_mb": round(ram_mb, 1),
            "vram_mb": round(vram_mb, 1),
            "idle_seconds": idle_sec,
            "last_error": self.last_error,
        }


_converter: Optional[RVCVoiceConverter] = None


def get_rvc_converter(model_name: str = "akeno") -> RVCVoiceConverter:
    global _converter
    if _converter is None or _converter.model_name != model_name:
        _converter = RVCVoiceConverter(model_name=model_name)
    return _converter


def get_rvc_status(model_name: str = "akeno") -> Dict[str, Any]:
    return get_rvc_converter(model_name).status()


def unload_rvc_now() -> Dict[str, Any]:
    if _converter is not None:
        return _converter.unload()
    _trim_process_memory()
    ram_mb, vram_mb = _get_memory_usage_mb()
    return {
        "ok": True,
        "was_loaded": False,
        "ram_mb": round(ram_mb, 1),
        "vram_mb": round(vram_mb, 1),
    }


def unload_rvc_if_idle(idle_sec: int) -> bool:
    if idle_sec <= 0 or _converter is None or not _converter.loaded:
        return False
    if _converter.last_used_at > 0 and (time.monotonic() - _converter.last_used_at) >= float(idle_sec):
        _converter.unload()
        return True
    return False
