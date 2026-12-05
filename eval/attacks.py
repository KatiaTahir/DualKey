"""SIMULATED presentation attacks (no physical printer or second screen was available).

Every function here produces an artificial attack sample. Results from them are labelled "simulated" and do not
replace real printed-photo / phone-replay tests (see eval/spoof_tests.md for the instructions).
"""
from __future__ import annotations

import io
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np


def to_webcam_canvas(rgb: np.ndarray, size=(640, 480), face_frac=0.55, rng=None) -> np.ndarray:
    """Place a (square, face-centred) VoxCeleb frame on a 640x480 canvas the way a webcam would frame a face."""
    w, h = size
    side = int(h * face_frac / 0.55 * 0.9)
    img = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_CUBIC)
    canvas = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 12)          # blurred "room" background from the same frame
    x0, y0 = (w - side) // 2, (h - side) // 2
    canvas[y0:y0 + side, x0:x0 + side] = img
    return canvas


def jpeg(rgb: np.ndarray, q=85) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def screen_recapture(rgb: np.ndarray, rng: np.random.Generator, pitch=3, zoom=None, angle=None) -> np.ndarray:
    """A face shown on an LCD/phone screen and filmed by a webcam.

    The image is drawn on an RGB-stripe sub-pixel grid (one physical pixel = `pitch` camera-independent units),
    then resampled by the camera at a non-integer scale and a small rotation, which aliases the grid into moiré.
    Adds screen gamma/contrast loss, a faint glass reflection, sensor noise and JPEG."""
    h, w = rgb.shape[:2]
    zoom = zoom or rng.uniform(2.2, 2.9)
    angle = angle if angle is not None else rng.uniform(-4, 4)
    up = cv2.resize(rgb, (w * pitch, h * pitch), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    mask = np.zeros((1, w * pitch, 3), np.float32)
    for c in range(3):
        mask[0, c::pitch, c] = 1.0
    grid = np.ones((h * pitch, 1, 1), np.float32)
    grid[pitch - 1::pitch] = 0.35                          # black matrix between pixel rows
    alpha = rng.uniform(0.25, 0.45)                          # visibility of the sub-pixel structure
    screen = up * ((1 - alpha) + alpha * mask * grid * 3.0 / (1 + 2 * 0.35 / pitch))
    screen = 255 * (np.clip(screen, 0, 255) / 255) ** 0.9   # screen gamma
    M = cv2.getRotationMatrix2D((w * pitch / 2, h * pitch / 2), angle, 1.0 / zoom * pitch / pitch)
    out_w, out_h = int(w * pitch / zoom), int(h * pitch / zoom)
    M[0, 2] -= (w * pitch - out_w) / 2
    M[1, 2] -= (h * pitch - out_h) / 2
    cam = cv2.warpAffine(screen, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    cam = cv2.GaussianBlur(cam, (0, 0), 0.4)
    cam = 12 + cam * 0.92                                     # contrast loss / black level of a lit screen
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.5) * h
    cam += 35 * np.exp(-(((xx - cx) / (0.18 * w)) ** 2 + ((yy - cy) / (0.10 * h)) ** 2))[..., None]
    cam += rng.normal(0, 2.0, cam.shape)
    return jpeg(np.clip(cam, 0, 255).astype(np.uint8), 85)


def printed_photo(rgb: np.ndarray, rng: np.random.Generator, cell=3) -> np.ndarray:
    """A face printed on paper (halftone dots, paper tint, reduced dynamic range) and photographed."""
    h, w = rgb.shape[:2]
    out = np.empty_like(rgb, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for c, ang in enumerate((15, 75, 0)):
        t = np.deg2rad(ang)
        u = (xx * np.cos(t) + yy * np.sin(t)) * (2 * np.pi / cell)
        v = (-xx * np.sin(t) + yy * np.cos(t)) * (2 * np.pi / cell)
        screen = (np.cos(u) * np.cos(v) + 1) / 2                     # 0..1 dot pattern
        ink = 1 - rgb[..., c].astype(np.float32) / 255
        out[..., c] = np.where(screen < ink, 0.0, 1.0)
    out = cv2.GaussianBlur(out, (0, 0), 0.8)
    out = 0.65 * out + 0.35 * cv2.GaussianBlur(rgb.astype(np.float32) / 255, (0, 0), 1.0)
    paper = np.array([245, 240, 228], np.float32) / 255
    out = (0.12 + 0.80 * out) * paper * 255
    out += rng.normal(0, 2.5, out.shape)
    return jpeg(np.clip(out, 0, 255).astype(np.uint8), 85)


def tilt(rgb: np.ndarray, yaw_deg=0.0, pitch_deg=0.0) -> np.ndarray:
    """Rotate a flat picture in 3-D (what an attacker does with a printed photo to fake a head turn)."""
    h, w = rgb.shape[:2]
    f = 1.2 * w
    pts = np.float32([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    ry, rx = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    p = pts @ (Ry @ Rx).T + [0, 0, f * 1.6]
    proj = np.float32(np.c_[p[:, 0] / p[:, 2] * f * 1.6 + w / 2, p[:, 1] / p[:, 2] * f * 1.6 + h / 2])
    H = cv2.getPerspectiveTransform(np.float32(pts[:, :2] + [w / 2, h / 2]), proj)
    return cv2.warpPerspective(rgb, H, (w, h), borderMode=cv2.BORDER_REPLICATE)


# ------------------------------------------------------------------------------------------------ audio
def loudspeaker_replay(wav: np.ndarray, rng: np.random.Generator, sr=16000) -> np.ndarray:
    """A recording played through a phone speaker and re-recorded: band-limit 300-3800 Hz, mild clipping,
    short room reverb, noise."""
    from scipy.signal import butter, lfilter
    b, a = butter(4, [300 / (sr / 2), 3800 / (sr / 2)], btype="band")
    y = lfilter(b, a, wav)
    y = np.tanh(2.5 * y) / np.tanh(2.5)
    ir = np.exp(-np.arange(int(0.25 * sr)) / (0.04 * sr)) * rng.normal(0, 1, int(0.25 * sr))
    ir[0] = 1.0
    y = np.convolve(y, ir / np.abs(ir).sum() * 3)[: len(wav)]
    y = y / (np.abs(y).max() + 1e-9) * 0.7 + rng.normal(0, 0.003, len(y))
    return y.astype(np.float32)


def tts_digits(digits: str, out_dir: Path, rate: int = -1) -> np.ndarray | None:
    """Synthetic speech of the digits using the Windows built-in SAPI voice (System.Speech). None if unavailable."""
    path = Path(out_dir) / "tts.wav"
    text = " ".join(digits)
    ps = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
          "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
          f"$s.SetOutputToWaveFile('{path}', $f); $s.Rate = {rate}; $s.Speak('{text}'); $s.Dispose()")
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=60, check=True)
        with wave.open(str(path)) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        return x
    except Exception:  # noqa: BLE001
        return None
    finally:
        path.unlink(missing_ok=True)


def wav_bytes(x: np.ndarray, sr=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()
