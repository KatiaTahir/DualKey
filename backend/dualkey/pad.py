"""Presentation-attack detection (anti-spoofing).

Face:
* MiniFASNetV2 + V1SE (minivision-ai, Apache-2.0): print / screen texture, real-face probability.
* FFT moiré score: narrow-band periodic peaks that a camera picks up when it films a screen.
* Specular glare score: large saturated low-colour blobs (glossy photo paper, glass of a phone screen).
* Micro-movement: a live face jitters between frames; an injected still image does not.
Voice:
* AASIST (clovaai, MIT): synthetic / converted speech, bona-fide probability.
* faster-whisper base.en: which digits were spoken (one-time phrase defeats replayed recordings).

Model files are hash-pinned (models/pad/SHA256SUMS). Any load failure raises, so the server fails closed.
"""
from __future__ import annotations

import hashlib
import re
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .aasist import Model as AasistModel
from .minifasnet import MiniFASNetV1SE, MiniFASNetV2

PAD_DIR = config.MODELS / "pad"
AASIST_SAMPLES = 64600
AASIST_CONFIG = {"first_conv": 128, "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]], "gat_dims": [64, 32],
                 "pool_ratios": [0.5, 0.7, 0.5, 0.5], "temperatures": [2.0, 2.0, 100.0, 100.0]}
# Digits-only prompt: on 80 test clips it raised exact 6-digit transcriptions from 59 to 73 versus the old
# wording (which also leaked words like "read" into the output). No number words, so nothing can be parsed as a digit.
WHISPER_PROMPT = "4, 9, 0, 7, 2, 5. 8, 1, 6, 3, 0, 9. 2, 7, 5, 0, 3, 8."
_WORDS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "won": "1", "two": "2", "to": "2", "too": "2", "three": "3",
          "tree": "3", "four": "4", "for": "4", "fore": "4", "five": "5", "six": "6", "sex": "6", "seven": "7",
          "eight": "8", "ate": "8", "nine": "9", "nein": "9"}


def digits_from_text(text: str) -> str:
    out = []
    for token in re.findall(r"[a-z]+|\d+", text.lower()):
        if token.isdigit():
            out.append(token)
        elif token in _WORDS:
            out.append(_WORDS[token])
    return "".join(out)


def edit_distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def verify_hashes(folder: Path = PAD_DIR) -> None:
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        expected, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} does not match its pinned hash")


def _load_fas(factory, path: Path):
    net = factory(conv6_kernel=(5, 5))
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in state.items()})
    return net.eval()


def _crop_box(width, height, box, scale):
    x, y, w, h = box
    scale = min((height - 1) / h, (width - 1) / w, scale)
    new_w, new_h, cx, cy = w * scale, h * scale, x + w / 2, y + h / 2
    x0, y0, x1, y1 = cx - new_w / 2, cy - new_h / 2, cx + new_w / 2, cy + new_h / 2
    if x0 < 0:
        x1, x0 = x1 - x0, 0
    if y0 < 0:
        y1, y0 = y1 - y0, 0
    if x1 > width - 1:
        x0, x1 = x0 - (x1 - width + 1), width - 1
    if y1 > height - 1:
        y0, y1 = y0 - (y1 - height + 1), height - 1
    return int(max(x0, 0)), int(max(y0, 0)), int(x1), int(y1)


# ---------------------------------------------------------------- hand-crafted cues (no model)
MOIRE_LO, MOIRE_HI = 20.0, 80.0    # peak/median ratios mapped to score 0 and 1 (score 0.5 = ratio 40)


def moire_score(rgb: np.ndarray, box) -> float:
    """0..1, log-scaled from moire_ratio()."""
    ratio = moire_ratio(rgb, box)
    if ratio <= 0:
        return 0.0
    return float(np.clip((np.log(ratio) - np.log(MOIRE_LO)) / (np.log(MOIRE_HI) - np.log(MOIRE_LO)), 0.0, 1.0))


def moire_ratio(rgb: np.ndarray, box) -> float:
    """ Peak-to-background ratio of periodic energy in the mid/high spatial-frequency band of the face.

    The crop is taken at native resolution, aligned to the 8x8 JPEG grid, and the JPEG block harmonics
    (multiples of N/8) are notched out so ordinary JPEG compression does not look like a screen."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    x, y, w, h = box
    n = int(min(w, h) * 0.8) // 16 * 16
    n = max(32, min(n, 256))
    cx, cy = x + w / 2, y + h / 2
    x0 = int(max(0, min(gray.shape[1] - n, cx - n / 2))) // 8 * 8
    y0 = int(max(0, min(gray.shape[0] - n, cy - n / 2))) // 8 * 8
    patch = gray[y0:y0 + n, x0:x0 + n]
    if patch.shape != (n, n):
        return 0.0
    patch = patch - cv2.GaussianBlur(patch, (0, 0), 3)          # keep the fine texture only
    win = np.outer(np.hanning(n), np.hanning(n))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(patch * win)))
    fy, fx = np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing="ij")
    r = np.hypot(fx, fy) / (n / 2)
    band = (r > 0.25) & (r < 0.95)
    step = n // 8
    grid = ((np.abs(fx) % step) <= 1) | ((np.abs(fx) % step) >= step - 1) | \
           ((np.abs(fy) % step) <= 1) | ((np.abs(fy) % step) >= step - 1)
    band &= ~grid
    vals = mag[band]
    if vals.size < 50:
        return 0.0
    k = max(4, vals.size // 400)
    peak = float(np.mean(np.sort(vals)[-k:]))
    return peak / (float(np.median(vals)) + 1e-6)


def glare_score(rgb: np.ndarray, box) -> float:
    """Fraction of the face box covered by the largest saturated, colourless blob."""
    x, y, w, h = (int(round(v)) for v in box)
    face = rgb[max(y, 0):y + h, max(x, 0):x + w]
    if face.size == 0:
        return 0.0
    hsv = cv2.cvtColor(face, cv2.COLOR_RGB2HSV)
    mask = ((hsv[..., 2] >= 245) & (hsv[..., 1] <= 40)).astype(np.uint8)
    if mask.sum() == 0:
        return 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    largest = stats[1:, cv2.CC_STAT_AREA].max() if n > 1 else 0
    return float(largest / mask.size)


def micro_motion(groups: list[list[tuple[np.ndarray, np.ndarray, float]]]) -> dict:
    """groups: bursts of (gray face patch 64x64, landmarks (478,2), inter-ocular px) captured ~120 ms apart.

    Returns the median over consecutive pairs of: landmark motion (fraction of inter-ocular distance) and
    pixel temporal change (grey levels). A real camera + live face always shows both; a repeated still image
    shows neither."""
    lm, px = [], []
    for g in groups:
        for (p0, l0, d0), (p1, l1, _) in zip(g, g[1:]):
            lm.append(float(np.mean(np.linalg.norm(l1 - l0, axis=1)) / max(d0, 1.0)))
            px.append(float(np.mean(np.abs(p1.astype(np.float32) - p0.astype(np.float32)))))
    if not lm:
        return {"score": 0.0, "landmark_motion": 0.0, "pixel_change": 0.0, "pairs": 0}
    lmm, pxm = float(np.median(lm)), float(np.median(px))
    score = 0.5 * min(1.0, lmm / 0.004) + 0.5 * min(1.0, pxm / 1.0)
    return {"score": round(score, 3), "landmark_motion": round(lmm, 5), "pixel_change": round(pxm, 3),
            "pairs": len(lm)}


class PadEngine:
    def __init__(self, load_whisper: bool = True):
        verify_hashes()
        self.fas = [(2.7, _load_fas(MiniFASNetV2, PAD_DIR / "2.7_80x80_MiniFASNetV2.pth")),
                    (4.0, _load_fas(MiniFASNetV1SE, PAD_DIR / "4_0_0_80x80_MiniFASNetV1SE.pth"))]
        self.aasist = AasistModel(AASIST_CONFIG)
        self.aasist.load_state_dict(torch.load(PAD_DIR / "AASIST.pth", map_location="cpu", weights_only=True))
        self.aasist.eval()
        self.whisper = None
        if load_whisper:
            from faster_whisper import WhisperModel
            self.whisper = WhisperModel(str(config.MODELS / "whisper-base.en"), device="cpu", compute_type="int8",
                                        cpu_threads=4)
        self._fas_lock, self._aasist_lock, self._whisper_lock = threading.Lock(), threading.Lock(), threading.Lock()

    @torch.no_grad()
    def face_real_prob(self, rgb: np.ndarray, box) -> float:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        total = np.zeros(3)
        with self._fas_lock:
            for scale, net in self.fas:
                x0, y0, x1, y1 = _crop_box(width, height, box, scale)
                crop = cv2.resize(bgr[y0:y1 + 1, x0:x1 + 1], (80, 80))
                tensor = torch.from_numpy(crop.transpose(2, 0, 1)).float().unsqueeze(0)
                total += F.softmax(net(tensor), dim=1)[0].numpy()
        return float(total[1] / len(self.fas))

    @torch.no_grad()
    def voice_real_prob(self, wav: np.ndarray) -> float:
        n = AASIST_SAMPLES
        if len(wav) < n:
            wav = np.tile(wav, n // max(len(wav), 1) + 1)[:n]
        starts = list(range(0, len(wav) - n + 1, n // 2))
        batch = torch.from_numpy(np.stack([wav[s:s + n] for s in starts]).astype(np.float32))
        with self._aasist_lock:
            probs = F.softmax(self.aasist(batch)[1], dim=1)[:, 1].numpy()
        return float(np.mean(probs))

    def transcribe(self, wav: np.ndarray) -> str:
        import librosa
        # leading/trailing silence makes whisper stop early and drop the last digits
        trimmed, _ = librosa.effects.trim(wav.astype(np.float32), top_db=30)
        wav = trimmed if len(trimmed) >= 8000 else wav
        with self._whisper_lock:
            segments, _ = self.whisper.transcribe(wav.astype(np.float32), language="en", beam_size=5,
                                                  vad_filter=False, condition_on_previous_text=False,
                                                  initial_prompt=WHISPER_PROMPT, without_timestamps=True)
            return " ".join(s.text for s in segments).strip()

    def heard_digits(self, wav: np.ndarray) -> str:
        return digits_from_text(self.transcribe(wav))
