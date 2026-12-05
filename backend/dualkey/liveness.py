"""Server-side liveness: every challenge action is re-measured from the submitted frames.

Nothing the browser reports is used for a decision. The pure functions here take server measurements only.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import config
from .face import Observation


@dataclass
class FrameRec:
    """Everything kept about one submitted frame. Lives in memory for the attempt only."""
    tag: str                  # "baseline" or the action name
    obs: Observation
    texture: float
    moire: float
    glare: float
    patch: np.ndarray         # 64x64 grey face patch for micro-movement
    iod: float                # inter-ocular distance in px


def face_patch(rgb: np.ndarray, box) -> np.ndarray:
    x, y, w, h = (int(round(v)) for v in box)
    crop = rgb[max(y, 0):y + h, max(x, 0):x + w]
    if crop.size == 0:
        return np.zeros((64, 64), np.uint8)
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA)


def inter_ocular(obs: Observation) -> float:
    p = obs.landmarks
    return float(np.linalg.norm(p[[33, 133]].mean(0) - p[[362, 263]].mean(0)))


def summarize(recs: list[FrameRec]) -> dict:
    """Median pose / EAR / geometry over a burst."""
    o = [r.obs for r in recs]
    return {"yaw": float(np.median([x.yaw for x in o])), "pitch": float(np.median([x.pitch for x in o])),
            "roll": float(np.median([x.roll for x in o])), "ear": float(np.median([x.ear for x in o])),
            "ear_left": float(np.median([x.ear_left for x in o])), "ear_right": float(np.median([x.ear_right for x in o])),
            "blink": float(np.median([x.blink for x in o])),
            "a": float(np.median([x.nose_ab[0] for x in o])), "b": float(np.median([x.nose_ab[1] for x in o]))}


def required_for(action: str, base: dict) -> dict:
    if action == "turn_left":
        return {"delta_yaw_min": config.TURN_YAW_DEG}
    if action == "turn_right":
        return {"delta_yaw_max": -config.TURN_YAW_DEG}
    if action == "look_up":
        return {"delta_pitch_min": config.LOOK_PITCH_DEG}
    if action == "look_down":
        return {"delta_pitch_max": -config.LOOK_PITCH_DEG}
    if action == "close_eyes":
        return {"ear_below": round(config.EAR_CLOSED_REL * base["ear"], 3)}
    if action == "open_eyes":
        return {"ear_above": round(config.EAR_OPEN_REL * base["ear"], 3)}
    raise ValueError(action)


GEOMETRY_SIGN = {"turn_left": ("a", 1.0), "turn_right": ("a", -1.0), "look_up": ("b", -1.0), "look_down": ("b", 1.0)}
GEOMETRY_MIN = {"a": config.GEOMETRY_MIN_SHIFT, "b": config.GEOMETRY_MIN_SHIFT * 0.6}


def geometry_shift(action: str, base: dict, m: dict) -> dict:
    """Signed shift of the nose in the eye/mouth affine frame, in the direction the action should move it.
    A flat photo or screen keeps this ~0 however it is tilted (affine invariance); a real head moves it."""
    if action not in GEOMETRY_SIGN:
        return {"nose_shift": 0.0, "expected_shift": False, "consistent": True}
    axis, sign = GEOMETRY_SIGN[action]
    shift = sign * (m[axis] - base[axis])
    return {"nose_shift": round(float(shift), 4), "expected_shift": True, "min_shift": GEOMETRY_MIN[axis],
            "consistent": bool(shift >= GEOMETRY_MIN[axis])}


def frame_passes(action: str, base: dict, o: Observation) -> bool:
    if action == "turn_left":
        return o.yaw - base["yaw"] >= config.TURN_YAW_DEG
    if action == "turn_right":
        return o.yaw - base["yaw"] <= -config.TURN_YAW_DEG
    if action == "look_up":
        return o.pitch - base["pitch"] >= config.LOOK_PITCH_DEG
    if action == "look_down":
        return o.pitch - base["pitch"] <= -config.LOOK_PITCH_DEG
    if action == "close_eyes":
        return o.ear < config.EAR_CLOSED_REL * base["ear"] or o.blink >= config.BLINK_BLENDSHAPE
    if action == "open_eyes":
        return o.ear >= config.EAR_OPEN_REL * base["ear"] and o.blink < config.BLINK_BLENDSHAPE
    raise ValueError(action)


def check_step(action: str, base: dict, recs: list[FrameRec]) -> dict:
    """An action passes when at least 2 of the burst's frames (or all, for a burst of 1-2) show it."""
    m = summarize(recs)
    hits = sum(frame_passes(action, base, r.obs) for r in recs)
    need = 2 if len(recs) >= 3 else len(recs)
    passed = hits >= need
    measured = {"yaw": round(m["yaw"], 2), "pitch": round(m["pitch"], 2), "roll": round(m["roll"], 2),
                "ear": round(m["ear"], 4), "blink": round(m["blink"], 3),
                "delta_yaw": round(m["yaw"] - base["yaw"], 2), "delta_pitch": round(m["pitch"] - base["pitch"], 2),
                "frames_showing_action": hits, "frames": len(recs)}
    return {"action": action, "passed": bool(passed), "measured": measured, "required": required_for(action, base),
            "geometry": geometry_shift(action, base, m), "summary": m}


STEP_MESSAGES = {"turn_left": "Head turned left", "turn_right": "Head turned right", "look_up": "Looked up",
                 "look_down": "Looked down", "close_eyes": "Eyes closed", "open_eyes": "Eyes open"}
STEP_FAIL = {"turn_left": "Turn your head further to your left", "turn_right": "Turn your head further to your right",
             "look_up": "Tilt your head further up", "look_down": "Tilt your head further down",
             "close_eyes": "Close both eyes fully", "open_eyes": "Open your eyes wide"}


def _check(key, label, passed, score, threshold, detail, reason):
    return {"key": key, "label": label, "passed": bool(passed), "score": None if score is None else round(float(score), 4),
            "threshold": threshold, "detail": detail, "reason": reason}


def passive_checks(actions: list[str], steps: list[dict], frames: list[FrameRec], micro: dict,
                   same_person: float, same_min: float = 0.55) -> list[dict]:
    """All liveness/anti-spoof checks for the face phase. Order = order the UI shows them."""
    checks = []
    n_ok = sum(1 for s in steps if s["passed"])
    checks.append(_check("challenge", "Random challenge (4 actions)", n_ok == len(actions), n_ok / max(len(actions), 1),
                         1.0, f"{n_ok}/{len(actions)} actions verified on the server",
                         "The requested head/eye movements were not performed"))
    if "close_eyes" in actions:
        close = next(s for s in steps if s["action"] == "close_eyes")
        opened = next((s for s in steps if s["action"] == "open_eyes"), None)
        ok = close["passed"] and opened is not None and opened["passed"]
        checks.append(_check("blink", "Blink (eye aspect ratio)", ok, close["measured"]["ear"],
                             close["required"]["ear_below"],
                             f"EAR closed {close['measured']['ear']:.3f}, reopened "
                             f"{opened['measured']['ear'] if opened else 0:.3f}", "No real blink was seen"))
    tex = [f.texture for f in frames]
    checks.append(_check("texture", "Print/screen texture (MiniFASNet)", np.mean(tex) >= config.TEXTURE_MIN,
                         np.mean(tex), config.TEXTURE_MIN,
                         f"Mean real-face score {np.mean(tex):.2f} (lowest {min(tex):.2f}) over {len(tex)} frames",
                         "Printed-photo or screen texture detected"))
    mo = float(np.median([f.moire for f in frames]))
    checks.append(_check("moire", "Screen moiré (FFT)", mo <= config.MOIRE_MAX, mo, config.MOIRE_MAX,
                         f"Median periodic-peak score {mo:.2f}", "Screen moiré pattern detected"))
    gl = float(np.median([f.glare for f in frames]))
    checks.append(_check("glare", "Specular glare", gl <= config.GLARE_MAX, gl, config.GLARE_MAX,
                         f"Largest glare blob covers {100 * gl:.1f}% of the face",
                         "Glossy reflection like a photo or phone screen detected"))
    checks.append(_check("micro_motion", "Natural micro-movement", micro["score"] >= config.MICRO_MOTION_MIN,
                         micro["score"], config.MICRO_MOTION_MIN,
                         f"Landmark jitter {micro['landmark_motion']:.4f}, pixel change {micro['pixel_change']:.2f}",
                         "Frames are frozen: a still image was submitted"))
    geo = [s["geometry"] for s in steps if s["geometry"]["expected_shift"]]
    worst = min((g["nose_shift"] / g["min_shift"] for g in geo), default=0.0)
    checks.append(_check("flat_surface", "3-D geometry across poses", bool(geo) and worst >= 1.0,
                         min((g["nose_shift"] for g in geo), default=0.0),
                         config.GEOMETRY_MIN_SHIFT,
                         f"Smallest nose shift {min((g['nose_shift'] for g in geo), default=0):.3f} "
                         f"over {len(geo)} pose changes",
                         "Face moved like a flat picture, not a 3-D head"))
    checks.append(_check("same_person", "Same person in every frame", same_person >= same_min,
                         same_person, same_min, f"Lowest frame-to-baseline similarity {same_person:.2f}",
                         "A different face appeared during the challenge"))
    single = all(f.obs.count == 1 for f in frames)
    checks.append(_check("single_face", "Exactly one face", single, 1.0 if single else 0.0, 1.0,
                         f"{len(frames)} frames checked", "More than one face in view"))
    return checks
