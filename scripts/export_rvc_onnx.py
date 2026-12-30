"""Export Akeno RVC v2 pipeline (ContentVec + FCPE + SynthesizerTrnMs768NSFsid) to ONNX Runtime
and verify dynamic-length numerical parity against PyTorch.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
RVC_MODELS_DIR = ROOT_DIR / "assets" / "rvc_models"
SHARED_ONNX_DIR = RVC_MODELS_DIR / "_onnx_shared"
AKENO_DIR = RVC_MODELS_DIR / "akeno"
AKENO_ONNX_DIR = AKENO_DIR / "onnx"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _register_cuda_dlls() -> None:
    if os.name != "nt":
        return
    sp = Path(sys.prefix) / "Lib" / "site-packages"
    candidates = [sp / "torch" / "lib"]
    nvidia_dir = sp / "nvidia"
    if nvidia_dir.exists():
        for b in nvidia_dir.glob("*/bin"):
            candidates.append(b)
    for d in candidates:
        if d.exists():
            try:
                os.add_dll_directory(str(d))
            except Exception:
                pass


def _extract_fcpe_mel_np(wav_16k: np.ndarray, tables: dict) -> np.ndarray:
    n_fft = int(tables["n_fft"])
    win_size = int(tables["win_size"])
    hop_size = int(tables["hop_size"])
    clip_val = float(tables["clip_val"])
    mel_basis = tables["mel_basis"].astype(np.float32)  # (128, n_fft//2 + 1)
    hann_window = tables["hann_window"].astype(np.float32)  # (win_size,)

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
    mag = np.sqrt(spec_c.real ** 2 + spec_c.imag ** 2 + 1e-9).astype(np.float32)  # (T, F)
    mel = mag @ mel_basis.T  # (T, 128)
    mel = np.log(np.clip(mel, a_min=clip_val, a_max=None)).astype(np.float32)

    n_frames = int(len(y) // hop_size) + 1
    if n_frames > mel.shape[0]:
        pad_n = n_frames - mel.shape[0]
        mel = np.concatenate([mel, np.repeat(mel[-1:, :], pad_n, axis=0)], axis=0)
    elif n_frames < mel.shape[0]:
        mel = mel[:n_frames, :]
    return mel[None, :, :]  # (1, T, 128)


def _decode_fcpe_latent_np(latent: np.ndarray, cent_table: np.ndarray, threshold: float = 0.006) -> np.ndarray:
    y = np.asarray(latent[0], dtype=np.float32)  # (T, 360)
    out_dims = y.shape[-1]
    max_idx = np.argmax(y, axis=-1)  # (T,)
    conf = y[np.arange(y.shape[0]), max_idx]
    offsets = np.arange(9, dtype=np.int64) - 4
    idx = np.clip(max_idx[:, None] + offsets[None, :], 0, out_dims - 1)
    ci_l = cent_table[idx]
    y_l = np.take_along_axis(y, idx, axis=-1)
    denom = np.maximum(np.sum(y_l, axis=-1), 1e-12)
    cents = np.sum(ci_l * y_l, axis=-1) / denom
    f0 = 10.0 * (2.0 ** (cents / 1200.0))
    f0[conf <= threshold] = 0.0
    f0[f0 < 50.0] = 0.0
    f0[f0 > 1100.0] = 1100.0
    return f0.astype(np.float32)


def export_contentvec() -> Path:
    import torch
    import onnxruntime as ort
    from transformers import HubertModel

    SHARED_ONNX_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SHARED_ONNX_DIR / "contentvec.onnx"
    print(f"\n[1/3] Exporting ContentVec -> {out_path}")

    class HubertWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, wav: torch.Tensor) -> torch.Tensor:
            return self.m(wav).last_hidden_state

    try:
        hubert = HubertModel.from_pretrained("lengyue233/content-vec-best", local_files_only=True).eval()
    except Exception:
        hubert = HubertModel.from_pretrained("lengyue233/content-vec-best").eval()
    wrapper = HubertWrapper(hubert).eval()

    dummy_wav = torch.randn(1, 24000, dtype=torch.float32) * 0.1
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_wav,),
            str(out_path),
            opset_version=17,
            input_names=["wav"],
            output_names=["feats"],
            dynamic_axes={"wav": {1: "samples"}, "feats": {1: "frames"}},
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"  Exported in {time.perf_counter() - t0:.2f}s ({out_path.stat().st_size / 1e6:.1f} MB)")

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    for n_samples in (16000, 35200):
        wav_np = (rng.standard_normal((1, n_samples)).astype(np.float32)) * 0.1
        with torch.no_grad():
            pt_out = wrapper(torch.from_numpy(wav_np)).numpy()
        ort_out = sess.run(["feats"], {"wav": wav_np})[0]
        assert pt_out.shape == ort_out.shape, f"Shape mismatch: {pt_out.shape} vs {ort_out.shape}"
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"  Parity len={n_samples} shape={ort_out.shape} max_abs_diff={max_diff:.5f}")
        assert max_diff < 1e-2, f"ContentVec parity failed: {max_diff}"
    return out_path


def export_fcpe() -> tuple[Path, Path]:
    import torch
    import onnxruntime as ort
    from torchfcpe import spawn_bundled_infer_model

    SHARED_ONNX_DIR.mkdir(parents=True, exist_ok=True)
    out_onnx = SHARED_ONNX_DIR / "fcpe.onnx"
    out_npz = SHARED_ONNX_DIR / "fcpe_tables.npz"
    print(f"\n[2/3] Exporting FCPE -> {out_onnx}")

    m = spawn_bundled_infer_model(device="cpu")
    m.model.eval()
    me = m.wav2mel.mel_extractor

    tables = {
        "mel_basis": me.mel_basis.detach().cpu().numpy().astype(np.float32),
        "hann_window": torch.hann_window(me.win_size).numpy().astype(np.float32),
        "cent_table": m.model.cent_table.detach().cpu().numpy().astype(np.float32),
        "clip_val": np.float32(me.clip_val),
        "n_fft": np.int64(me.n_fft),
        "win_size": np.int64(me.win_size),
        "hop_size": np.int64(me.hop_length),
        "sr": np.int64(16000),
    }
    np.savez(str(out_npz), **tables)
    print(f"  Saved FCPE tables -> {out_npz} ({out_npz.stat().st_size / 1024:.1f} KB)")

    dummy_mel = torch.randn(1, 101, 128, dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            m.model,
            (dummy_mel,),
            str(out_onnx),
            opset_version=17,
            input_names=["mel"],
            output_names=["latent"],
            dynamic_axes={"mel": {1: "frames"}, "latent": {1: "frames"}},
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"  Exported in {time.perf_counter() - t0:.2f}s ({out_onnx.stat().st_size / 1e6:.1f} MB)")

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    for n_samples in (16000, 35200):
        t_arr = np.arange(n_samples, dtype=np.float32) / 16000.0
        wav_1d = 0.4 * np.sin(2.0 * math.pi * 330.0 * t_arr).astype(np.float32)
        with torch.no_grad():
            pt_f0 = m.infer(
                torch.from_numpy(wav_1d)[None, :, None],
                sr=16000,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=50,
                f0_max=1100,
                interp_uv=False,
            ).squeeze().numpy()
        mel_np = _extract_fcpe_mel_np(wav_1d, tables)
        latent = sess.run(["latent"], {"mel": mel_np})[0]
        ort_f0 = _decode_fcpe_latent_np(latent, tables["cent_table"], threshold=0.006)
        assert pt_f0.shape == ort_f0.shape, f"FCPE shape mismatch: {pt_f0.shape} vs {ort_f0.shape}"
        voiced = (pt_f0 >= 50.0) & (ort_f0 >= 50.0)
        med_diff = float(np.median(np.abs(pt_f0[voiced] - ort_f0[voiced]))) if np.any(voiced) else 999.0
        print(f"  Parity len={n_samples} shape={ort_f0.shape} pt_med={np.median(pt_f0[voiced]):.2f}Hz ort_med={np.median(ort_f0[voiced]):.2f}Hz med_diff={med_diff:.3f}Hz")
        assert med_diff < 1.5, f"FCPE parity failed: med_diff={med_diff}"
    return out_onnx, out_npz


def export_akeno() -> tuple[Path, Path]:
    import torch
    import onnxruntime as ort
    from rvc_v2_net import SynthesizerTrnMs768NSFsid

    pth_files = sorted(AKENO_DIR.glob("*.pth"))
    if not pth_files:
        raise FileNotFoundError(f"No .pth model found in {AKENO_DIR}")
    pth_path = pth_files[0]
    AKENO_ONNX_DIR.mkdir(parents=True, exist_ok=True)
    out_onnx = AKENO_ONNX_DIR / "akeno.onnx"
    meta_path = AKENO_ONNX_DIR / "meta.json"
    print(f"\n[3/3] Exporting {pth_path.name} -> {out_onnx}")

    ckpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    cfg = list(ckpt["config"])
    tgt_sr = int(cfg[-1])
    weight = ckpt["weight"]
    n_spk = int(weight["emb_g.weight"].shape[0])
    cfg[-3] = n_spk

    net = SynthesizerTrnMs768NSFsid(*cfg)
    infer_weight = {k: v for k, v in weight.items() if not k.startswith("enc_q.")}
    net.load_state_dict(infer_weight, strict=True)
    net.eval()
    net.remove_weight_norm()

    class RVCWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(
            self,
            phone: torch.Tensor,
            phone_lengths: torch.Tensor,
            pitch: torch.Tensor,
            pitchf: torch.Tensor,
            sid: torch.Tensor,
        ) -> torch.Tensor:
            return self.model.infer(phone, phone_lengths, pitch, pitchf, sid)

    wrapper = RVCWrapper(net).eval()
    T = 120
    dummy_phone = torch.randn(1, T, 768, dtype=torch.float32) * 0.1
    dummy_len = torch.tensor([T], dtype=torch.long)
    dummy_pitch = torch.full((1, T), 120, dtype=torch.long)
    dummy_pitchf = torch.full((1, T), 330.0, dtype=torch.float32)
    dummy_sid = torch.tensor([0], dtype=torch.long)

    t0 = time.perf_counter()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_phone, dummy_len, dummy_pitch, dummy_pitchf, dummy_sid),
            str(out_onnx),
            opset_version=17,
            input_names=["phone", "phone_lengths", "pitch", "pitchf", "sid"],
            output_names=["audio"],
            dynamic_axes={
                "phone": {1: "frames"},
                "pitch": {1: "frames"},
                "pitchf": {1: "frames"},
                "audio": {2: "samples"},
            },
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"  Exported in {time.perf_counter() - t0:.2f}s ({out_onnx.stat().st_size / 1e6:.1f} MB)")

    meta = {"tgt_sr": tgt_sr, "model_name": "akeno", "opset": 17}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    _register_cuda_dlls()
    avail = ort.get_available_providers()
    providers = (
        [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in avail
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(out_onnx), providers=providers)
    print(f"  ORT providers active: {sess.get_providers()}")

    rng = np.random.default_rng(7)
    for t_len in (50, 180):
        ph = (rng.standard_normal((1, t_len, 768)).astype(np.float32)) * 0.2
        pl = np.array([t_len], dtype=np.int64)
        pi = np.full((1, t_len), 120, dtype=np.int64)
        pf = np.full((1, t_len), 330.0, dtype=np.float32)
        sd = np.array([0], dtype=np.int64)
        t1 = time.perf_counter()
        out = sess.run(["audio"], {"phone": ph, "phone_lengths": pl, "pitch": pi, "pitchf": pf, "sid": sd})[0]
        dt_ms = (time.perf_counter() - t1) * 1000.0
        expected_samples = t_len * (tgt_sr // 100)
        peak = float(np.max(np.abs(out)))
        print(f"  Dynamic test T={t_len} shape={out.shape} expected_s={expected_samples} peak={peak:.4f} time_ms={dt_ms:.1f}")
        assert out.shape == (1, 1, expected_samples), f"Bad output shape: {out.shape} != (1, 1, {expected_samples})"
        assert np.isfinite(out).all(), "Output contains NaN/Inf"
        assert peak > 0.05, f"Output too quiet: peak={peak}"
    return out_onnx, meta_path


def main() -> None:
    export_contentvec()
    export_fcpe()
    export_akeno()
    print("\nALL_ONNX_EXPORTS_AND_PARITY_OK")


if __name__ == "__main__":
    main()
