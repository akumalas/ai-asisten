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

import subprocess
import threading
import wave
import io
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent
RVC_MODELS_DIR = ROOT_DIR / "assets" / "rvc_models"


def _get_ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _decode_mp3_to_16k_float(mp3_bytes: bytes) -> np.ndarray:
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
            "-b:a",
            bitrate,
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
    if emo == "angry":
        exp_factor = 1.28
    elif emo in ("happy", "surprised", "wink"):
        exp_factor = 1.26
    elif emo == "sad":
        exp_factor = 1.12
    elif emo in ("sultry", "thinking", "shy"):
        exp_factor = 1.18
    else:
        exp_factor = 1.22

    emo_shift_st = {
        "happy": 0.7,
        "surprised": 0.7,
        "angry": 0.55,
        "wave": 0.4,
        "wink": 0.4,
        "love": 0.30,
        "shy": 0.25,
        "sultry": -0.35,
        "thinking": -0.35,
        "sad": -0.55,
    }.get(emo, 0.0)

    if pm == "tsundere":
        exp_factor += 0.07
        emo_shift_st += 0.25

    # 2. Per-phrase dynamic pitch expansion + melodic contour + emotion sweet spot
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
        # Expand expressiveness and soft-clamp at +-6 semitones via tanh
        expanded_st = 6.0 * np.tanh((delta_st * exp_factor) / 6.0)

        # Normalized phrase progress [0..1]
        span = max(1, pe - ps)
        u = local_pos.astype(np.float32) / float(span)

        # Gentle onset arch (+0.40 st peaking around u=0.14)
        arc_st = 0.40 * np.exp(-((u - 0.14) / 0.18) ** 2)

        is_last = p_idx == len(phrases) - 1
        tail_st = np.zeros_like(u)
        if is_last and is_question:
            # Smooth natural rising question lift (+1.35 st over last ~220ms)
            rise_frames = min(22.0, max(8.0, float(span) * 0.40))
            dist_from_end = (float(span) - local_pos.astype(np.float32))
            q_ramp = np.clip(1.0 - dist_from_end / rise_frames, 0.0, 1.0)
            tail_st = 1.35 * (q_ramp * q_ramp)
        elif is_last and is_exclaim:
            # Bright lively lift at end of exclamation
            tail_st = 0.45 * np.clip((u - 0.55) / 0.45, 0.0, 1.0)
        else:
            # Warm gentle declination toward statement end (-0.55 st)
            tail_st = -0.55 * np.clip((u - 0.65) / 0.35, 0.0, 1.0)

        total_log = med_log + (expanded_st + arc_st + tail_st + emo_shift_st) * ln2_12
        out[ps : pe + 1][mask] = np.clip(np.exp(total_log), 55.0, 1050.0).astype(np.float32)

    # 3. Organic sustained-vowel warmth (5.2Hz, +-0.13 st faded in after 120ms)
    for rs, re_ in runs:
        run_len = re_ - rs + 1
        if run_len >= 22:
            idx_arr = np.arange(run_len, dtype=np.float32)
            # Fade in after 12 frames (120ms) over next 8 frames
            env = np.clip((idx_arr - 12.0) / 8.0, 0.0, 1.0)
            vib_st = 0.13 * env * np.sin(2.0 * np.pi * 5.2 * (idx_arr * 0.01))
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
        self.tgt_sr = 48000
        self.net_g = None
        self.hubert = None
        self.fcpe = None
        self.index = None
        self.big_npy = None
        self.last_error = ""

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
            import faiss
            import torch
            from transformers import HubertModel
            from torchfcpe import spawn_bundled_infer_model
            from rvc_v2_net import SynthesizerTrnMs768NSFsid

            pth_path, idx_path = self._find_model_files()
            if not pth_path:
                raise FileNotFoundError(f"File model .pth tidak ditemukan di {RVC_MODELS_DIR / self.model_name}")

            self.device = "cuda" if torch.cuda.is_available() else "cpu"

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

            self.loaded = True
            self.last_error = ""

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
        import torch
        import torch.nn.functional as F

        self.ensure_loaded()
        audio_16k = _decode_mp3_to_16k_float(mp3_bytes)
        if len(audio_16k) < 1600:
            return mp3_bytes

        # Pad gently at ends so short phrases don't clip
        pad = np.zeros(1600, dtype=np.float32)
        wav = np.concatenate([pad, audio_16k, pad])

        with self._lock, torch.inference_mode():
            wav_t = torch.from_numpy(wav).unsqueeze(0).to(self.device)

            # 1. Extract 768-dim ContentVec features (50Hz)
            feats = self.hubert(wav_t).last_hidden_state  # (1, T_50, 768)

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

        # Trim padded edges proportionally (48kHz = 3x 16kHz)
        trim = int(1600 * (self.tgt_sr / 16000))
        if len(out_np) > trim * 2 + 4800:
            out_np = out_np[trim:-trim]

        return _encode_float_to_mp3(out_np, sr=self.tgt_sr, bitrate="192k")

    def status(self) -> Dict[str, Any]:
        pth_path, idx_path = self._find_model_files()
        cuda_ok = False
        gpu_name = ""
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass
        return {
            "ok": bool(pth_path),
            "model_name": self.model_name,
            "pth_file": pth_path.name if pth_path else "",
            "index_file": idx_path.name if idx_path else "",
            "loaded": self.loaded,
            "device": self.device if self.loaded else ("cuda" if cuda_ok else "cpu"),
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "sample_rate": self.tgt_sr,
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
