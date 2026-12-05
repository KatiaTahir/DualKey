"""Login decision: liveness (already passed to reach here) AND phrase AND real speech AND face >= T_f AND
voice >= T_v AND the claimed user is the best match among enrolled users by a margin.

Best match: fused score s_u = (face_u + voice_u) / 2 over every enrolled user u. The claimed user must have the
highest s_u, at least `margin` above the runner-up. With a single enrolled user the margin test is vacuous.
"""
from __future__ import annotations

import numpy as np


def _pct(x):
    return None if x is None else int(round(100 * min(max(x, 0.0), 1.0)))


def empty_decision(username: str, verdict: str, code: str, reason: str, granted: bool = False) -> dict:
    return {"granted": granted, "verdict": verdict, "reason_code": code, "reason": reason, "username": username,
            "face": {"score": None, "threshold": None, "percent": None, "passed": None},
            "voice": {"score": None, "threshold": None, "percent": None, "passed": None},
            "liveness": {"passed": None},
            "best_match": {"passed": None, "margin": None, "required_margin": None},
            "elapsed_ms": None}


def best_match(claimed: str, face_probe, voice_probe, templates: dict) -> tuple[bool, float | None]:
    fused = {u: (float(face_probe @ tf) + float(voice_probe @ tv)) / 2 for u, (tf, tv) in templates.items()}
    if claimed not in fused:
        return False, None
    others = [s for u, s in fused.items() if u != claimed]
    if not others:
        return True, None
    return fused[claimed] > max(others), float(fused[claimed] - max(others))


def decide_login(claimed: str, face_probe, voice_probe, templates: dict, thr, phrase_ok: bool = True,
                 synth_ok: bool = True) -> dict:
    if not synth_ok:
        d = empty_decision(claimed, "SPOOF DETECTED", "spoof_voice", "The synthetic-voice screen flagged this recording")
        d["liveness"]["passed"] = True
        return d
    if not phrase_ok:
        d = empty_decision(claimed, "ACCESS DENIED", "phrase_mismatch",
                           "The spoken digits did not match the phrase (possible replayed recording)")
        d["liveness"]["passed"] = True
        return d
    if voice_probe is None:
        d = empty_decision(claimed, "ACCESS DENIED", "bad_audio", "No usable speech in the recording")
        d["liveness"]["passed"] = True
        return d
    if claimed not in templates:
        d = empty_decision(claimed, "ACCESS DENIED", "no_match", "Face and voice did not match an enrolled user")
        d["liveness"]["passed"] = True
        return d
    tf, tv = templates[claimed]
    fs, vs = float(face_probe @ tf), float(voice_probe @ tv)
    f_ok, v_ok = fs >= thr.face, vs >= thr.voice
    top, margin = best_match(claimed, face_probe, voice_probe, templates)
    bm_ok = top and (margin is None or margin >= thr.margin)
    granted = f_ok and v_ok and bm_ok
    if granted:
        code, reason = "ok", f"Face, voice and liveness all matched {claimed}"
    elif not f_ok and not v_ok:
        code, reason = "no_match", "Neither the face nor the voice matched"
    elif not f_ok:
        code, reason = "face_mismatch", "The face did not match the claimed user"
    elif not v_ok:
        code, reason = "voice_mismatch", "The voice did not match the claimed user"
    else:
        code, reason = "not_best_match", "Another enrolled user matched about as well, so access is refused"
    return {"granted": granted, "verdict": "ACCESS GRANTED" if granted else "ACCESS DENIED", "reason_code": code,
            "reason": reason, "username": claimed,
            "face": {"score": round(fs, 4), "threshold": thr.face, "percent": _pct(fs), "passed": f_ok},
            "voice": {"score": round(vs, 4), "threshold": thr.voice, "percent": _pct(vs), "passed": v_ok},
            "liveness": {"passed": True},
            "best_match": {"passed": bool(bm_ok), "margin": None if margin is None else round(margin, 4),
                           "required_margin": thr.margin},
            "elapsed_ms": None}


def accept_matrix(face_s: np.ndarray, voice_s: np.ndarray, tf: float, tv: float, margin: float) -> np.ndarray:
    """Vectorised version of the same rule for the evaluation: rows = probes, cols = enrolled templates.
    Entry (i, j) is True when probe i claiming identity j would be accepted."""
    fused = (face_s + voice_s) / 2
    srt = np.sort(fused, axis=1)
    top, second = srt[:, -1:], srt[:, -2:-1] if fused.shape[1] > 1 else np.full_like(srt[:, -1:], -np.inf)
    is_top = fused >= top
    best_ok = is_top & ((fused - second) >= margin)
    return (face_s >= tf) & (voice_s >= tv) & best_ok
