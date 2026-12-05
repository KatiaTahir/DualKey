"""Voice: ECAPA-TDNN speaker embedding (SpeechBrain, VoxCeleb) plus the display features for the frontend.

Display features are computed from the PROBE audio only. Stored templates never leave the server.
"""
from __future__ import annotations

import base64
import io
import threading
import wave

import numpy as np
import torch

from . import config

SR = 16000


class AudioError(ValueError):
    pass


def decode_wav(data: bytes) -> np.ndarray:
    """16 kHz mono WAV (16-bit PCM or 32-bit float) -> float32 in [-1, 1]. Decoded in memory only."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        # Python's wave module rejects WAVE_FORMAT_IEEE_FLOAT; parse that by hand
        wav = _decode_float_wav(data)
        if wav is None:
            raise AudioError(f"Unreadable WAV: {e}") from e
        return wav
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise AudioError("WAV must be 16-bit PCM or 32-bit float")
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return _resample(x, rate)


def _decode_float_wav(data: bytes) -> np.ndarray | None:
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos, fmt, payload = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = (int.from_bytes(body[0:2], "little"), int.from_bytes(body[2:4], "little"),
                   int.from_bytes(body[4:8], "little"), int.from_bytes(body[14:16], "little"))
        elif cid == b"data":
            payload = body
        pos += 8 + size + (size & 1)
    if fmt is None or payload is None or fmt[0] != 3 or fmt[3] != 32:
        return None
    x = np.frombuffer(payload[: len(payload) // 4 * 4], dtype="<f4").astype(np.float32)
    if fmt[1] > 1:
        x = x[: len(x) // fmt[1] * fmt[1]].reshape(-1, fmt[1]).mean(1)
    return _resample(x, fmt[2])


def _resample(x: np.ndarray, rate: int) -> np.ndarray:
    if not np.isfinite(x).all():
        raise AudioError("WAV contains invalid samples")
    if rate != SR:
        if rate < 8000 or rate > 96000:
            raise AudioError("Unsupported sample rate")
        import librosa
        x = librosa.resample(x, orig_sr=rate, target_sr=SR)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def trim_silence(wav: np.ndarray, top_db: float = 35.0) -> np.ndarray:
    import librosa
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db)
    return trimmed if len(trimmed) >= SR // 2 else wav


def l2norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class VoiceEngine:
    def __init__(self, device: str = "cpu"):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        src = str(config.MODELS / "ecapa")
        self.model = EncoderClassifier.from_hparams(source=src, savedir=src, run_opts={"device": device},
                                                    local_strategy=LocalStrategy.NO_LINK)
        self.model.eval()
        self._lock = threading.Lock()

    @torch.no_grad()
    def embed(self, wav: np.ndarray) -> np.ndarray | None:
        wav = trim_silence(wav)
        if len(wav) < SR // 4:
            return None
        with self._lock:
            emb = self.model.encode_batch(torch.from_numpy(wav).float().unsqueeze(0)).squeeze().numpy()
        return l2norm(emb)


# ---------------------------------------------------------------- display features
def quantize(v: np.ndarray) -> list[int]:
    v = np.asarray(v, dtype=np.float32)
    m = float(np.max(np.abs(v))) or 1.0
    return [int(x) for x in np.round(127 * v / m).astype(np.int8)]


def waveform(wav: np.ndarray, points: int = 400) -> dict:
    if len(wav) < points:
        wav = np.pad(wav, (0, points - len(wav)))
    chunks = np.array_split(wav, points)
    return {"points": points, "min": [round(float(c.min()), 4) for c in chunks],
            "max": [round(float(c.max()), 4) for c in chunks]}


def spectrogram(wav: np.ndarray, n_mels: int = 64, hop: int = 512) -> dict:
    import librosa
    mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_fft=1024, hop_length=hop, n_mels=n_mels, fmax=8000)
    db = librosa.power_to_db(mel, ref=np.max, top_db=80.0)          # (n_mels, T) in [-80, 0]
    u8 = np.clip((db + 80.0) / 80.0 * 255.0, 0, 255).astype(np.uint8).T  # (T, n_mels) row-major
    return {"n_mels": n_mels, "frames": int(u8.shape[0]), "hop_ms": round(1000 * hop / SR, 1), "fmax": 8000,
            "encoding": "base64-uint8, row-major [frames][n_mels], 0=-80 dB, 255=0 dB",
            "data": base64.b64encode(u8.tobytes()).decode()}


def mfcc(wav: np.ndarray, n: int = 20, max_frames: int = 100) -> dict:
    import librosa
    m = librosa.feature.mfcc(y=wav, sr=SR, n_mfcc=n, n_fft=512, hop_length=160, n_mels=40)  # (n, T)
    idx = np.linspace(0, m.shape[1] - 1, min(max_frames, m.shape[1])).astype(int)
    return {"n": n, "means": [round(float(x), 2) for x in m.mean(1)],
            "frames": [[round(float(x), 2) for x in m[:, i]] for i in idx], "frame_count": int(len(idx))}


def display_features(wav: np.ndarray, probe: np.ndarray | None) -> dict:
    out = {"duration_s": round(len(wav) / SR, 2), "waveform": waveform(wav), "spectrogram": spectrogram(wav),
           "mfcc": mfcc(wav)}
    out["embedding_preview"] = None if probe is None else {
        "dims": int(len(probe)), "values": quantize(probe), "scale": "int8 = round(127 * v / max|v|)"}
    return out
