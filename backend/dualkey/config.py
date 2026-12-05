"""Paths, fixed parameters and the measured decision thresholds.

The face/voice thresholds are read from eval/report.json (written by eval/evaluate.py, tuned on the DEV
identities). If that file is missing the conservative fallbacks below are used and /api/config says so.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[2]          # ...\DualKey
MODELS = ROOT / "models"
FRONTEND_DIST = ROOT / "frontend" / "dist"
REPORT_JSON = ROOT / "eval" / "report.json"


def data_dir() -> Path:
    """Per-user app data (key + database). Never inside the project folder."""
    override = os.environ.get("DUALKEY_DATA_DIR")
    if override:
        return Path(override)
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "DualKey"


# ---------------------------------------------------------------- challenge
CHALLENGE_TTL_S = 90
POSE_ACTIONS = ("turn_left", "turn_right", "look_up", "look_down")
ALL_ACTIONS = POSE_ACTIONS + ("close_eyes", "open_eyes")
BLINK_PAIR_PROB = 0.75            # chance the 4 actions include the close→open eyes pair
PHRASE_DIGITS = 6
ENROLL_PHRASES = 3
BASELINE_FRAMES = 3
FRAMES_PER_STEP = 3
FRAME_INTERVAL_MS = 120
MAX_BASELINE_TRIES = 3
STEP_RETRIES = 1

# ---------------------------------------------------------------- liveness (server-side measurement)
TURN_YAW_DEG = 15.0
LOOK_PITCH_DEG = 10.0
EAR_CLOSED_ABS = 0.17             # shown to the UI; server uses the baseline-relative rule below too
EAR_OPEN_ABS = 0.23
EAR_CLOSED_REL = 0.65             # closed if EAR < 0.65 x baseline EAR (or blink blendshape >= 0.5)
EAR_OPEN_REL = 0.80               # open again if EAR >= 0.80 x baseline EAR
BLINK_BLENDSHAPE = 0.5
FRONTAL_MAX_DEG = 20.0
GEOMETRY_MIN_SHIFT = 0.06         # nose shift (eye-distance units) a real 3-D head shows on a 15 deg turn
SAME_PERSON_MIN_BY_MODEL = {"facenet": 0.55, "arcface": 0.35}   # cosine between frames of one attempt; ArcFace
# DEV impostor clip-pairs: 99.9th pct 0.225, max 0.404 (FaceNet: 99.9th pct 0.51). See eval/report.md.
FACE_CONF_MIN = 0.90

# ---------------------------------------------------------------- passive anti-spoof
TEXTURE_MIN = 0.50                # MiniFASNet real-face probability (model's own rule)
MOIRE_MAX = 0.50                  # = peak/median ratio 40; calibrated in eval/spoof_check.py (spoof_tests.md)
GLARE_MAX = 0.12                  # weak cue: only large saturated reflections (real frames reached 0.058)
MICRO_MOTION_MIN = 0.15           # natural movement score across baseline frames
# AASIST bona-fide prob. 0.0006 (95% of long DEV clips pass) wrongly flagged 17% of real 3 s phrases; at 2e-5 it flagged
# 0 of 60 real 3 s phrases and still caught 60% of clean TTS digits (eval/pad_calibration.json, aasist.deployed).
VOICE_REAL_MIN = 2e-05
PHRASE_MAX_ERRORS = 2  # of 6 digits; a replayed recording of other digits still fails
PHRASE_RETRIES = 2  # extra tries per enrollment phrase before the attempt ends

# ---------------------------------------------------------------- limits
MAX_JPEG_BYTES = 1_500_000
MAX_SIDE = 1280
MAX_AUDIO_S = 15.0
MIN_AUDIO_S = 1.5
IP_PER_MINUTE = 12  # new attempts (POST /api/challenge) per minute per IP; steps inside an attempt are bounded by its token
USER_FAILURES = 5
USER_WINDOW_S = 600
LOCKOUT_BASE_S = 60
LOCKOUT_MAX_S = 3600

# ---------------------------------------------------------------- decision fallbacks (used only without a report)
FALLBACK_FACE_T = 0.60
FALLBACK_VOICE_T = 0.50
FALLBACK_MARGIN = 0.05
FAR_TARGET = 0.001


def synthetic_voice_label() -> str:
    """Honest label for the AASIST gate, using the measured TTS catch rate from eval/pad_calibration.json."""
    try:
        cal = json.loads((ROOT / "eval" / "pad_calibration.json").read_text(encoding="utf-8"))["aasist"]
        dep = cal.get("deployed")
        if dep:
            t = dep["tts_clean_digits"]
            rate = f"caught {100 * t['caught']:.0f}% of {t['n']} clean TTS clips in our test"
        else:
            rate = f"caught {100 * cal['tts_caught_at_threshold']:.0f}% of {cal['tts']['n']} TTS clips in our test"
    except (OSError, KeyError, ValueError, TypeError):
        rate = "catch rate not measured"
    return f"Synthetic-voice screen (advisory strength: {rate})"


@dataclass
class Thresholds:
    face: float = FALLBACK_FACE_T
    voice: float = FALLBACK_VOICE_T
    margin: float = FALLBACK_MARGIN
    far_target: float = FAR_TARGET
    source: str = "fallback (eval/report.json not found)"
    face_model: str = "facenet"
    summary: dict = field(default_factory=dict)
    face_duplicate: float = FALLBACK_FACE_T   # strict threshold for the enrollment duplicate-face check

    @property
    def same_person(self) -> float:
        return SAME_PERSON_MIN_BY_MODEL.get(self.face_model, 0.55)


def load_thresholds(path: Path = REPORT_JSON) -> Thresholds:
    """Deployed thresholds from the evaluation. env DUALKEY_PROFILE=strict selects the strict DEV-tuned profile."""
    try:
        rep = json.loads(Path(path).read_text(encoding="utf-8"))
        d = dict(rep["deployed"])
        want = os.environ.get("DUALKEY_PROFILE")
        profiles = rep.get("dev", {}).get("profiles", {})
        if want and want != d.get("profile") and want in profiles:
            p = profiles[want]
            d.update(face_threshold=p["face_threshold"], voice_threshold=p["voice_threshold"], margin=p["margin"],
                     profile=want)
        summary = dict(rep.get("summary_by_profile", {}).get(d.get("profile"), rep.get("summary", {})))
        summary["profile"] = d.get("profile")
        strict_face = float(profiles.get("strict", {}).get("face_threshold", d["face_threshold"]))
        return Thresholds(face=float(d["face_threshold"]), voice=float(d["voice_threshold"]),
                          face_duplicate=max(strict_face, float(d["face_threshold"])),
                          margin=float(d.get("margin", FALLBACK_MARGIN)),
                          far_target=float(d.get("far_target", FAR_TARGET)),
                          source=f"{path.name} ({d.get('profile', 'default')} profile, tuned on DEV)",
                          face_model=d.get("face_model", "facenet"), summary=summary)
    except (OSError, KeyError, ValueError, TypeError):
        return Thresholds()
