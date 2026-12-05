"""Attempt orchestration: challenge -> baseline -> 4 steps -> face (liveness + PAD) -> voice -> decision.

Media is decoded in memory, kept only on the in-memory Attempt, and wiped when the attempt ends.
"""
from __future__ import annotations

import io
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, UnidentifiedImageError

from . import config
from .challenge import Attempt, ChallengeBook, ChallengeError
from .decide import decide_login, empty_decision
from .face import FaceEngine, l2norm, quality
from .liveness import (STEP_FAIL, STEP_MESSAGES, FrameRec, check_step, face_patch, inter_ocular, passive_checks,
                       summarize)
from .pad import PadEngine, edit_distance, micro_motion, moire_score, glare_score
from .ratelimit import RateLimiter
from .store import TemplateStore, normalize_username
from .voice import AudioError, VoiceEngine, decode_wav, display_features


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None,
                 diagnostics: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.retry_after = status, code, message, retry_after
        self.diagnostics = diagnostics


def decode_jpeg(data: bytes) -> np.ndarray:
    if len(data) > config.MAX_JPEG_BYTES:
        raise ApiError(413, "too_large", "A frame is larger than 1.5 MB")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format != "JPEG":
            raise ApiError(400, "bad_request", "Frames must be JPEG")
        if max(img.size) > config.MAX_SIDE:
            raise ApiError(413, "too_large", f"Frame longest side must be <= {config.MAX_SIDE} px")
        return np.asarray(img.convert("RGB"))
    except (UnidentifiedImageError, OSError) as e:
        raise ApiError(400, "bad_request", "A frame could not be decoded as JPEG") from e


class Engine:
    def __init__(self, store: TemplateStore | None = None, load_models: bool = True):
        self.started = time.time()
        self.store = store or TemplateStore()
        self.limiter = RateLimiter()
        self.book = ChallengeBook()
        self.thresholds = config.load_thresholds()
        self.synthetic_label = config.synthetic_voice_label()
        self.face: FaceEngine | None = None
        self.voice: VoiceEngine | None = None
        self.pad: PadEngine | None = None
        self.ready = False
        self.load_error: str | None = None
        self.models = dict.fromkeys(("face", "landmarks", "voice", "face_pad", "voice_pad", "asr"), False)
        self._pool = ThreadPoolExecutor(max_workers=3)
        if load_models:
            self.load()

    # ------------------------------------------------------------ startup
    def load(self) -> None:
        try:
            self.face = FaceEngine(model=self.thresholds.face_model)
            self.models["face"] = self.models["landmarks"] = True
            self.voice = VoiceEngine()
            self.models["voice"] = True
            self.pad = PadEngine()
            self.models["face_pad"] = self.models["voice_pad"] = self.models["asr"] = True
            self.warm_up()
            self.ready = True
        except Exception as e:  # fail closed: every attempt route answers 503
            self.load_error = f"{type(e).__name__}: {e}"
            raise

    def warm_up(self) -> None:
        """Run every model once so the first real attempt is not slow."""
        rng = np.random.default_rng(0)
        img = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
        self.face.observe(img)
        if self.face.model == "arcface":
            dummy = np.zeros((112, 112, 3), np.uint8)
        else:
            import torch
            dummy = torch.zeros((3, 160, 160))
        self.face.embed_crops([dummy])
        self.pad.face_real_prob(img, (200, 120, 200, 240))
        moire_score(img, (200, 120, 200, 240))
        wav = (0.05 * rng.standard_normal(16000 * 3)).astype(np.float32)
        self.voice.embed(wav)
        self.pad.voice_real_prob(wav)
        self.pad.transcribe(wav)
        display_features(wav, None)

    def require_ready(self) -> None:
        if not self.ready:
            if self.load_error:
                raise ApiError(503, "engine_unavailable", "The recognition models failed to load")
            raise ApiError(503, "warming_up", "Models are still loading, try again in a few seconds")

    # ------------------------------------------------------------ challenge
    def new_challenge(self, mode: str, username: str, replace: bool = False) -> dict:
        self.require_ready()
        if mode not in ("login", "enroll"):
            raise ApiError(400, "bad_request", "mode must be 'login' or 'enroll'")
        user = normalize_username(username or "")
        if not (2 <= len(user) <= 32) or not all(c.isalnum() or c in "_.-" for c in user):
            raise ApiError(400, "bad_request", "Username must be 2-32 letters, digits, '_', '.' or '-'")
        exists = self.store.exists(user)
        if mode == "login" and not exists:
            raise ApiError(404, "unknown_user", f'No one is enrolled as "{user}". Check the spelling, or choose Enroll.')
        if mode == "enroll" and exists and not replace:
            raise ApiError(409, "username_taken", f'"{user}" is already enrolled. If that is you, you can re-enroll: '
                           "your face and voice must match the old enrollment, which is then replaced.")
        replacing = mode == "enroll" and exists
        if mode == "login" or replacing:
            wait = self.limiter.user_retry_after(user)
            if wait > 0:
                raise ApiError(429, "locked_out", f"Too many failed attempts. Try again in {int(wait)} s.", wait)
        token, att = self.book.issue(mode, user)
        att.replacing = replacing
        return {"token": token, "challenge_id": att.cid, "mode": mode, "username": user, "actions": att.actions,
                "phrases": att.phrases, "expires_at": round(att.deadline, 3), "ttl_s": config.CHALLENGE_TTL_S,
                "replaces_existing": replacing,
                "capture": {"baseline_frames": config.BASELINE_FRAMES, "frames_per_step": config.FRAMES_PER_STEP,
                            "frame_interval_ms": config.FRAME_INTERVAL_MS, "max_side": 640},
                "targets": {"turn_yaw_deg": config.TURN_YAW_DEG, "look_pitch_deg": config.LOOK_PITCH_DEG,
                            "ear_closed": config.EAR_CLOSED_ABS, "ear_open": config.EAR_OPEN_ABS}}

    def attempt(self, token: str | None) -> Attempt:
        self.require_ready()
        try:
            return self.book.resolve(token)
        except ChallengeError as e:
            raise ApiError(e.status, e.code, e.message) from e

    # ------------------------------------------------------------ frames
    def _records(self, images: list[np.ndarray], tag: str) -> list[FrameRec | None]:
        def one(rgb):
            obs = self.face.observe(rgb)
            if not obs.ok:
                return obs
            return FrameRec(tag=tag, obs=obs, texture=self.pad.face_real_prob(rgb, obs.box),
                            moire=moire_score(rgb, obs.box), glare=glare_score(rgb, obs.box),
                            patch=face_patch(rgb, obs.box), iod=inter_ocular(obs))
        return [one(im) for im in images]

    def baseline(self, att: Attempt, jpegs: list[bytes]) -> dict:
        with att.lock:
            if att.stage != "baseline":
                raise ApiError(409, "out_of_order", "The baseline was already accepted")
            if len(jpegs) != config.BASELINE_FRAMES:
                raise ApiError(400, "bad_request", f"Send exactly {config.BASELINE_FRAMES} baseline frames")
            images = [decode_jpeg(j) for j in jpegs]
            att.baseline_tries += 1
            recs = self._records(images, "baseline")
            bad = [r for r in recs if not isinstance(r, FrameRec)]
            if bad:
                if att.baseline_tries >= config.MAX_BASELINE_TRIES:
                    self._fail_attempt(att, "challenge_failed")
                msg = "More than one face in view" if any(b.reason == "multiple_faces" for b in bad) else \
                    "No face found. Face the camera in good light."
                light = float(np.mean([im.mean() for im in images]) / 255)
                raise ApiError(422, "no_face", msg, diagnostics={
                    "frames_without_face": len(bad), "frames": len(images),
                    "mediapipe_faces": [b.mp_faces for b in bad], "mtcnn_faces": [b.mtcnn_faces for b in bad],
                    "mean_brightness": round(light, 3),
                    "frame_size": [int(images[0].shape[1]), int(images[0].shape[0])],
                    "tries_left": max(config.MAX_BASELINE_TRIES - att.baseline_tries, 0)})
            m = summarize(recs)
            q = quality(images[0], recs[0].obs)
            if m["ear"] < 0.15 and "eyes_closed" not in q["issues"]:
                q["issues"].append("eyes_closed")
            ok = not q["issues"]
            if ok:
                att.baseline = m
                att.frames.extend(recs)
                att.stage = "steps"
            elif att.baseline_tries >= config.MAX_BASELINE_TRIES:
                self._fail_attempt(att, "challenge_failed")
                raise ApiError(409, "out_of_order", "Could not get a clear frontal face. Start a new attempt.")
            return {"ok": ok, "face": recs[0].obs.summary(images[0].shape),
                    "pose": {"yaw": round(m["yaw"], 2), "pitch": round(m["pitch"], 2), "roll": round(m["roll"], 2)},
                    "ear": {"left": round(m["ear_left"], 4), "right": round(m["ear_right"], 4),
                            "mean": round(m["ear"], 4)},
                    "quality": q, "tries_left": config.MAX_BASELINE_TRIES - att.baseline_tries,
                    "message": "Face locked" if ok else "Adjust: " + ", ".join(q["issues"]).replace("_", " ")}

    def step(self, att: Attempt, index: int, jpegs: list[bytes]) -> dict:
        with att.lock:
            if att.stage == "baseline":
                raise ApiError(409, "out_of_order", "Send the baseline frames first")
            if att.stage != "steps" or index != att.step_index:
                raise ApiError(409, "out_of_order", f"Expected step {att.step_index} now"
                               if att.stage == "steps" else "All challenge steps are already done")
            if not (1 <= len(jpegs) <= config.FRAMES_PER_STEP + 2):
                raise ApiError(400, "bad_request", f"Send {config.FRAMES_PER_STEP} frames for this step")
            images = [decode_jpeg(j) for j in jpegs]
            action = att.actions[index]
            recs = self._records(images, action)
            good = [r for r in recs if isinstance(r, FrameRec)]
            multiple = any(not isinstance(r, FrameRec) and r.reason == "multiple_faces" for r in recs)
            att.step_tries += 1
            if len(good) < max(1, len(recs) - 1) or multiple:
                res = {"action": action, "passed": False, "measured": None, "required": None,
                       "geometry": None, "message": "More than one face in view" if multiple else "Face lost"}
            else:
                res = check_step(action, att.baseline, good)
                res["message"] = STEP_MESSAGES[action] if res["passed"] else STEP_FAIL[action]
                emb = self.face.embed_crops([good[len(good) // 2].obs.crop])[0]
                base_emb = self._baseline_embedding(att)
                sim = float(emb @ base_emb)
                res["same_person"] = {"similarity": round(sim, 4), "passed": sim >= self.thresholds.same_person}
            retries_left = config.STEP_RETRIES + 1 - att.step_tries
            out = {"index": index, "action": action, "passed": res["passed"], "measured": res["measured"],
                   "required": res["required"], "geometry": res["geometry"], "same_person": res.get("same_person"),
                   "retries_left": max(retries_left, 0), "message": res["message"]}
            if res["passed"]:
                att.steps.append(res)
                att.frames.extend(good)
                att.step_index += 1
                att.step_tries = 0
                out["retries_left"] = config.STEP_RETRIES
                if att.step_index == len(att.actions):
                    att.stage = "face"
            elif retries_left <= 0:
                out["attempt_over"] = True
                out.update(self._fail_attempt(att, "challenge_failed"))
            return out

    def _baseline_embedding(self, att: Attempt) -> np.ndarray:
        if getattr(att, "_base_emb", None) is None:
            crops = [r.obs.crop for r in att.frames if r.tag == "baseline"]
            att._base_emb = l2norm(self.face.embed_crops(crops).mean(0))
        return att._base_emb

    def face_phase(self, att: Attempt) -> dict:
        with att.lock:
            if att.stage != "face":
                raise ApiError(409, "out_of_order", "Finish the 4 challenge steps first")
            frames = att.frames
            # Probe/template frames: frontal + mild angles, never the closed-eye burst.
            use = [r for r in frames if r.tag != "close_eyes" and abs(r.obs.yaw) <= 35 and abs(r.obs.pitch) <= 30]
            embs = self.face.embed_crops([r.obs.crop for r in use])
            base = self._baseline_embedding(att)
            same_person = float(np.min(embs @ base))
            groups = [[(r.patch, r.obs.landmarks, r.iod) for r in frames if r.tag == t]
                      for t in ["baseline"] + att.actions]
            micro = micro_motion(groups)
            checks = passive_checks(att.actions, att.steps, frames, micro, same_person, self.thresholds.same_person)
            passed = all(c["passed"] for c in checks)
            failing = next((c for c in checks if not c["passed"]), None)
            probe = l2norm(embs.mean(0))
            preview = probe.reshape(64, 8).mean(1)
            liveness = {"passed": passed, "verdict": "LIVENESS CONFIRMED" if passed else "SPOOF DETECTED",
                        "reason": f"All {len(checks)} liveness checks passed" if passed else failing["reason"],
                        "checks": checks}
            out = {"liveness": liveness,
                   "face": {"frames_used": len(use),
                            "embedding_preview": {"dims": 64, "values": [int(v) for v in np.round(
                                127 * preview / (np.abs(preview).max() + 1e-9)).astype(int)]}}}
            att.liveness = liveness
            if not passed:
                out["next"] = "denied"
                out["attempt_over"] = True
                out.update(self._fail_attempt(att, "spoof_face", liveness["reason"]))
                return out
            if att.mode == "enroll":
                templates = self.store.all_templates()
                if att.replacing:
                    old = templates.get(att.username)
                    # same strict threshold as the duplicate check: only the enrolled person may replace it
                    if old is None or float(probe @ old[0]) < self.thresholds.face_duplicate:
                        self._end(att)
                        self.store.bump("enroll_failed")
                        self.limiter.record_failure(att.username)
                        raise ApiError(409, "not_same_person",
                                       f'This face does not match the existing "{att.username}" enrollment, '
                                       "so it can't be replaced. Choose a different username.")
                for user, (tf, _) in templates.items():
                    if user == att.username:
                        continue
                    # strict (FAR 0.1% single-factor) threshold, so two different look-alikes are not blocked
                    if float(probe @ tf) >= self.thresholds.face_duplicate:
                        self._end(att)
                        self.store.bump("enroll_failed")
                        raise ApiError(409, "duplicate_face",
                                       f'Your face is already enrolled as "{user}". Log in as {user}, or re-enroll '
                                       f'"{user}" to replace that enrollment.')
                att.face_template = probe
            else:
                att.face_probe = probe
            att.stage = "voice"
            out["next"] = "voice"
            out["voice_expires_at"] = round(self.book.extend(att), 3)
            out["voice_ttl_s"] = config.CHALLENGE_TTL_S
            return out

    # ------------------------------------------------------------ voice
    def voice_phase(self, att: Attempt, wav_bytes: bytes, phrase_index: int) -> dict:
        t0 = time.perf_counter()
        with att.lock:
            if att.stage != "voice":
                raise ApiError(409, "out_of_order", "Finish the face step first")
            expected_index = len(att.voice_embs)
            if phrase_index != expected_index:
                raise ApiError(409, "out_of_order", f"Expected phrase_index {expected_index}")
            try:
                wav = decode_wav(wav_bytes)
            except AudioError as e:
                raise ApiError(400, "bad_request", str(e)) from e
            dur = len(wav) / 16000
            if dur > config.MAX_AUDIO_S:
                raise ApiError(413, "too_large", f"Audio must be at most {config.MAX_AUDIO_S:.0f} s")
            if dur < config.MIN_AUDIO_S:
                raise ApiError(400, "bad_request", f"Audio must be at least {config.MIN_AUDIO_S} s")
            expected = att.phrases[phrase_index].replace(" ", "")
            heard_job = self._pool.submit(self.pad.heard_digits, wav)
            real_job = self._pool.submit(self.pad.voice_real_prob, wav)
            emb_job = self._pool.submit(self.voice.embed, wav)
            heard, real, probe = heard_job.result(), real_job.result(), emb_job.result()
            dist = edit_distance(heard, expected)
            phrase_ok = dist <= config.PHRASE_MAX_ERRORS
            synth_ok = real >= config.VOICE_REAL_MIN
            voice = {"expected": expected, "heard": heard,
                     "phrase_check": {"passed": phrase_ok, "edit_distance": dist,
                                      "max_errors": config.PHRASE_MAX_ERRORS},
                     "synthetic": {"real_prob": float(f"{real:.4g}"), "threshold": config.VOICE_REAL_MIN,
                                   "passed": synth_ok, "label": self.synthetic_label, "strength": "advisory"}}
            voice.update(display_features(wav, probe))
            del wav
            out = {"phrase_index": phrase_index, "voice": voice, "enroll": None, "decision": None}
            if att.mode == "enroll":
                return self._enroll_voice(att, out, phrase_ok, synth_ok, probe, t0)
            return self._login_voice(att, out, phrase_ok, synth_ok, probe, t0)

    def _enroll_voice(self, att, out, phrase_ok, synth_ok, probe, t0):
        idx = out["phrase_index"]
        if not (phrase_ok and synth_ok) or probe is None:
            tries = att.phrase_tries.get(idx, 0) + 1
            att.phrase_tries[idx] = tries
            if tries > config.PHRASE_RETRIES:
                code = "spoof_voice" if not synth_ok else ("phrase_mismatch" if not phrase_ok else "bad_audio")
                out.update(self._fail_attempt(att, code))
                out["attempt_over"] = True
            out["enroll"] = {"phrases_done": len(att.voice_embs), "phrases_needed": len(att.phrases),
                             "enrolled": False, "retry_same_index": tries <= config.PHRASE_RETRIES}
            return out
        if att.replacing and idx == 0:
            # replacing an enrollment needs the full face + voice proof, exactly like a login
            old = self.store.all_templates().get(att.username)
            if old is None or float(probe @ old[1]) < self.thresholds.voice:
                self.limiter.record_failure(att.username)
                out.update(self._fail_attempt(att, "not_same_person",
                                              f'Your voice does not match the existing "{att.username}" enrollment, '
                                              "so it was not replaced."))
                out["attempt_over"] = True
                return out
        att.voice_embs.append(probe)
        done = len(att.voice_embs)
        out["enroll"] = {"phrases_done": done, "phrases_needed": len(att.phrases), "enrolled": False}
        if done < len(att.phrases):
            return out
        vt = l2norm(np.mean(att.voice_embs, axis=0))
        consistency = min(float(v @ vt) for v in att.voice_embs)
        if consistency < self.thresholds.voice:
            out.update(self._fail_attempt(att, "bad_audio",
                                          "The three voice samples do not sound like the same speaker"))
            out["attempt_over"] = True
            return out
        n_face = sum(1 for r in att.frames if r.tag != "close_eyes" and abs(r.obs.yaw) <= 35)
        try:
            if att.replacing:
                self.store.replace(att.username, att.face_template, vt, n_face, len(att.voice_embs))
            else:
                self.store.add(att.username, att.face_template, vt, n_face, len(att.voice_embs))
        except (sqlite3.IntegrityError, KeyError):
            # someone else enrolled (or deleted) this name while the attempt was running: nothing was saved
            self._end(att)
            raise ApiError(409, "username_taken", f'"{att.username}" changed while you were enrolling. Start again.')
        self.store.bump("enrollments")
        if att.replacing:
            self.limiter.record_success(att.username)
        out["enroll"]["enrolled"] = True
        msg = (f"{att.username} re-enrolled: the old enrollment was replaced" if att.replacing
               else f"{att.username} is enrolled")
        d = empty_decision(att.username, "ENROLLED", "enrolled", msg, granted=True)
        d["liveness"] = {"passed": True}
        d["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        out["decision"] = d
        self._end(att)
        return out

    def _login_voice(self, att, out, phrase_ok, synth_ok, probe, t0):
        if synth_ok and (not phrase_ok or probe is None):
            # misheard digits or no usable speech: let the user say the same phrase again (no decision yet)
            tries = att.phrase_tries.get(0, 0) + 1
            att.phrase_tries[0] = tries
            if tries <= config.PHRASE_RETRIES:
                out["retry_same_index"] = True
                return out
        decision = decide_login(att.username, att.face_probe, probe, self.store.all_templates(), self.thresholds,
                                phrase_ok=phrase_ok, synth_ok=synth_ok)
        decision["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
        out["decision"] = decision
        self.store.bump("attempts")
        self.store.bump(f"reason_{decision['reason_code']}")  # counts only, no biometric data
        if decision["granted"]:
            self.store.bump("granted")
            self.limiter.record_success(att.username)
        else:
            self.store.bump("spoof_detected" if decision["verdict"] == "SPOOF DETECTED" else "denied")
            self.limiter.record_failure(att.username)
        self._end(att)
        return out

    # ------------------------------------------------------------ endings
    def _end(self, att: Attempt) -> None:
        att._base_emb = None
        self.book.burn(att)

    def _fail_attempt(self, att: Attempt, code: str, reason: str | None = None) -> dict:
        reasons = {"challenge_failed": "The requested movement was not performed",
                   "spoof_face": reason or "Spoof detected", "spoof_voice": "The synthetic-voice screen flagged this recording",
                   "phrase_mismatch": "The spoken digits did not match the phrase", "bad_audio": reason or
                   "The voice sample could not be used"}
        spoof = code in ("spoof_face", "spoof_voice")
        if att.mode == "enroll":
            verdict = "SPOOF DETECTED" if spoof else "ENROLLMENT FAILED"
        else:
            verdict = "SPOOF DETECTED" if spoof else "ACCESS DENIED"
            self.store.bump("attempts")
            self.limiter.record_failure(att.username)
        # scoreboard: attempts = granted + denied + spoof_detected counts log-ins only; enrollment outcomes are separate
        if att.mode == "enroll":
            self.store.bump("enroll_spoof" if spoof else "enroll_failed")
        else:
            self.store.bump("spoof_detected" if spoof else "denied")
        d = empty_decision(att.username, verdict, code, reasons.get(code, reason or "Denied"), granted=False)
        d["liveness"] = {"passed": False if code in ("challenge_failed", "spoof_face") else
                         bool(att.liveness and att.liveness["passed"])}
        self._end(att)
        return {"decision": d}

    # ------------------------------------------------------------ info
    def health(self) -> dict:
        return {"status": "ok" if self.ready else ("error" if self.load_error else "warming"), "ready": self.ready,
                "error": self.load_error,
                "models": self.models, "enrolled_users": self.store.count(),
                "uptime_s": round(time.time() - self.started, 1), "version": config.VERSION}

    def public_config(self) -> dict:
        t = self.thresholds
        s = t.summary or {}
        return {
            "version": config.VERSION,
            "decision": {"rule": "liveness AND face>=T_f AND voice>=T_v AND claimed user is best match by margin",
                         "face_threshold": t.face, "voice_threshold": t.voice, "margin": t.margin,
                         "duplicate_face_threshold": t.face_duplicate,
                         "far_target": t.far_target, "threshold_source": t.source,
                         "face_model": {"arcface": "ArcFace (InsightFace w600k_r50, non-commercial licence)",
                                        "facenet": "FaceNet (InceptionResnetV1, VGGFace2)"}.get(t.face_model,
                                                                                               t.face_model),
                         "voice_model": "ECAPA-TDNN (SpeechBrain, VoxCeleb)"},
            "liveness": {"turn_yaw_deg": config.TURN_YAW_DEG, "look_pitch_deg": config.LOOK_PITCH_DEG,
                         "ear_closed": config.EAR_CLOSED_ABS, "ear_open": config.EAR_OPEN_ABS,
                         "ear_closed_rel": config.EAR_CLOSED_REL, "ear_open_rel": config.EAR_OPEN_REL,
                         "challenge_ttl_s": config.CHALLENGE_TTL_S, "actions": list(config.ALL_ACTIONS)},
            "pad": {"texture_min": config.TEXTURE_MIN, "moire_max": config.MOIRE_MAX, "glare_max": config.GLARE_MAX,
                    "micro_motion_min": config.MICRO_MOTION_MIN, "geometry_min_shift": config.GEOMETRY_MIN_SHIFT,
                    "same_person_min": self.thresholds.same_person, "voice_real_min": config.VOICE_REAL_MIN,
                    "voice_real_label": self.synthetic_label, "voice_real_strength": "advisory",
                    "phrase_max_errors": config.PHRASE_MAX_ERRORS},
            "capture": {"baseline_frames": config.BASELINE_FRAMES, "frames_per_step": config.FRAMES_PER_STEP,
                        "frame_interval_ms": config.FRAME_INTERVAL_MS, "max_side": 640, "jpeg_quality": 0.85,
                        "audio_sample_rate": 16000, "max_audio_s": config.MAX_AUDIO_S,
                        "min_audio_s": config.MIN_AUDIO_S, "enroll_phrases": config.ENROLL_PHRASES},
            "rate_limit": {"ip_per_minute": config.IP_PER_MINUTE, "user_failures": config.USER_FAILURES,
                           "user_window_s": config.USER_WINDOW_S},
            "eval": {"available": bool(s), **s, "source": "eval/report.json" if s else None},
            "demo": {"show_scores": True, "show_reasons": True},
        }
