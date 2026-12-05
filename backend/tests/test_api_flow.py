"""Full HTTP flow with scripted stand-ins for the neural models.

The frames are solid-colour JPEGs whose colour encodes the head pose and eye opening, so every step of the real
server logic (challenge, ordering, per-step verification, passive checks, decision, storage, rate limits) runs
for real while the model outputs are controlled. The real models are exercised by eval/spoof_check.py and
test_models.py.
"""
import io
import wave

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dualkey import config
from dualkey.app import create_app
from dualkey.config import Thresholds
from dualkey.engine import Engine
from dualkey.face import Observation
from dualkey.store import TemplateStore

RNG = np.random.default_rng(0)
FACES = [v / np.linalg.norm(v) for v in RNG.standard_normal((3, 512)).astype(np.float32)]
_o = FACES[2] - (FACES[2] @ FACES[0]) * FACES[0]
FACES[2] = 0.55 * FACES[0] + np.sqrt(1 - 0.55 ** 2) * _o / np.linalg.norm(_o)   # look-alike of person 0 (cos 0.55)
VOICES = [v / np.linalg.norm(v) for v in RNG.standard_normal((3, 192)).astype(np.float32)]
BASE_LM = RNG.uniform(200, 400, (478, 2)).astype(np.float32)
BASE_LM[[33, 133]] = [[250, 200], [280, 200]]
BASE_LM[[362, 263]] = [[320, 200], [350, 200]]


class World:
    person = 0          # who is in front of the camera
    speaker = 0         # whose voice is in the audio
    flat = False        # a flat photo: nose geometry never changes
    heard = None        # digits whisper "hears"; None = the expected phrase
    voice_real = 0.9


W = World()


class FakeFace:
    def observe(self, rgb):
        r, g, b = (int(x) for x in rgb[240, 320])
        if b < 8:
            return Observation(ok=False, count=0, reason="no_face")
        yaw, pitch, ear = (r - 128) / 2.0, (g - 128) / 2.0, b / 255.0
        a, bb = (0.0, 0.5) if W.flat else (yaw * 0.012, 0.5 - pitch * 0.008)
        lm = BASE_LM + RNG.normal(0, 1.0, BASE_LM.shape).astype(np.float32)
        return Observation(ok=True, count=1, box=(220.0, 140.0, 200.0, 200.0), det_prob=0.999, yaw=yaw, pitch=pitch,
                           roll=0.0, ear_left=ear, ear_right=ear, blink=0.9 if ear < 0.12 else 0.0, nose_ab=(a, bb),
                           landmarks=lm, crop=torch.tensor([float(W.person)]))

    def embed_crops(self, crops):
        out = np.stack([FACES[int(c[0])] + RNG.normal(0, 0.01, 512) for c in crops]).astype(np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


class FakeVoice:
    def embed(self, wav):
        return VOICES[W.speaker]


class FakePad:
    expected = ""

    def face_real_prob(self, rgb, box):
        return 0.95

    def voice_real_prob(self, wav):
        return W.voice_real

    def heard_digits(self, wav):
        return W.heard if W.heard is not None else FakePad.expected


def frame(yaw=0.0, pitch=0.0, ear=0.3):
    img = np.random.default_rng(1).integers(40, 200, (480, 640, 3)).astype(np.uint8)   # texture so it is not "blurry"
    img[220:260, 300:340] = (int(128 + 2 * yaw), int(128 + 2 * pitch), int(255 * ear))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return buf.tobytes()


ACTION_FRAME = {"turn_left": dict(yaw=22), "turn_right": dict(yaw=-22), "look_up": dict(pitch=15),
                "look_down": dict(pitch=-15), "close_eyes": dict(ear=0.08), "open_eyes": dict(ear=0.3)}


def wav_bytes(seconds=3.0):
    t = np.arange(int(16000 * seconds)) / 16000
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())
    return buf.getvalue()


def files(*frames):
    return [("frames", (f"{i}.jpg", f, "image/jpeg")) for i, f in enumerate(frames)]


@pytest.fixture()
def client(tmp_path):
    for k in ("person", "speaker", "flat", "heard", "voice_real"):
        setattr(W, k, getattr(World, k))
    eng = Engine(store=TemplateStore(db_path=tmp_path / "t.sqlite3", key=b"t" * 32), load_models=False)
    eng.face, eng.voice, eng.pad = FakeFace(), FakeVoice(), FakePad()
    eng.thresholds = Thresholds(face=0.5, voice=0.4, margin=0.05, source="test", face_duplicate=0.6)
    eng.limiter.ip_per_minute = 10_000
    eng.ready = True
    c = TestClient(create_app(engine=eng))
    c.engine = eng
    return c


def run_face(c, mode, user, step_override=None):
    r = c.post("/api/challenge", json={"mode": mode, "username": user})
    assert r.status_code == 200, r.text
    ch = r.json()
    h = {"X-Challenge": ch["token"]}
    r = c.post("/api/attempt/baseline", headers=h, files=files(frame(), frame(), frame()))
    assert r.status_code == 200 and r.json()["ok"], r.text
    for i, a in enumerate(ch["actions"]):
        kw = ACTION_FRAME[a] if step_override is None else step_override
        r = c.post(f"/api/attempt/step/{i}", headers=h, files=files(frame(**kw), frame(**kw), frame(**kw)))
        assert r.status_code == 200, r.text
        if not r.json()["passed"]:
            return ch, h, r.json()
    r = c.post("/api/attempt/face", headers=h)
    assert r.status_code == 200, r.text
    return ch, h, r.json()


def say(c, ch, h, idx):
    FakePad.expected = ch["phrases"][idx].replace(" ", "")
    return c.post("/api/attempt/voice", headers=h, data={"phrase_index": str(idx)},
                  files=[("audio", ("a.wav", wav_bytes(), "audio/wav"))])


def enroll(c, user, person=0):
    W.person = W.speaker = person
    ch, h, face = run_face(c, "enroll", user)
    assert face["liveness"]["passed"], face
    for i in range(3):
        r = say(c, ch, h, i)
        assert r.status_code == 200, r.text
    return r.json()


def login(c, user):
    ch, h, face = run_face(c, "login", user)
    if not face.get("liveness", {}).get("passed", False):
        return face
    r = say(c, ch, h, 0)
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------------------------------------- tests
def test_info_routes(client):
    h = client.get("/api/health").json()
    assert h["ready"] and h["status"] == "ok"
    cfg = client.get("/api/config").json()
    assert cfg["decision"]["face_threshold"] == 0.5 and cfg["capture"]["frames_per_step"] == 3
    assert set(client.get("/api/stats").json()) >= {"attempts", "granted", "denied", "spoof_detected"}
    assert client.get("/api/nope").status_code == 404


def test_enroll_then_login_granted(client):
    out = enroll(client, "Alice")
    assert out["enroll"]["enrolled"] and out["decision"]["verdict"] == "ENROLLED"
    v = out["voice"]
    assert v["spectrogram"]["n_mels"] == 64 and v["mfcc"]["n"] == 20 and len(v["mfcc"]["means"]) == 20
    assert v["waveform"]["points"] == 400 and v["embedding_preview"]["dims"] == 192
    out = login(client, "alice")
    d = out["decision"]
    assert d["granted"] and d["verdict"] == "ACCESS GRANTED" and d["face"]["passed"] and d["voice"]["passed"]
    assert client.get("/api/stats").json()["granted"] == 1


def test_face_response_has_every_check(client):
    enroll(client, "alice")
    _, _, face = run_face(client, "login", "alice")
    keys = [c["key"] for c in face["liveness"]["checks"]]
    for k in ("challenge", "texture", "moire", "glare", "micro_motion", "flat_surface", "same_person", "single_face"):
        assert k in keys
    assert face["liveness"]["verdict"] == "LIVENESS CONFIRMED" and face["next"] == "voice"
    assert face["voice_expires_at"] > 0 and face["face"]["embedding_preview"]["dims"] == 64


def test_impostor_denied(client):
    enroll(client, "alice", person=0)
    W.person = W.speaker = 1
    d = login(client, "alice")["decision"]
    assert not d["granted"] and d["reason_code"] == "no_match"


def test_voice_only_impostor_denied(client):
    enroll(client, "alice", person=0)
    W.person, W.speaker = 0, 1
    d = login(client, "alice")["decision"]
    assert not d["granted"] and d["reason_code"] == "voice_mismatch"


def test_flat_photo_is_spoof(client):
    enroll(client, "alice", person=0)
    W.flat = True
    out = login(client, "alice")
    assert out["liveness"]["verdict"] == "SPOOF DETECTED"
    assert not next(c for c in out["liveness"]["checks"] if c["key"] == "flat_surface")["passed"]
    assert out["decision"]["verdict"] == "SPOOF DETECTED" and out["attempt_over"]


def test_static_frames_fail_challenge(client):
    enroll(client, "alice", person=0)
    ch, h, step = run_face(client, "login", "alice", step_override={})
    assert not step["passed"] and step["retries_left"] == 1
    r = client.post("/api/attempt/step/0", headers=h, files=files(frame(), frame(), frame()))
    out = r.json()
    assert out["attempt_over"] and out["decision"]["reason_code"] == "challenge_failed"
    assert client.post("/api/attempt/face", headers=h).json()["error"]["code"] == "challenge_used"


def test_wrong_digits_and_synthetic_voice(client):
    enroll(client, "alice", person=0)
    W.heard = "000000"
    ch, h, face = run_face(client, "login", "alice")
    for _ in range(config.PHRASE_RETRIES):  # misheard digits: same phrase may be said again, no decision yet
        r = say(client, ch, h, 0).json()
        assert r["retry_same_index"] and r["decision"] is None
    assert say(client, ch, h, 0).json()["decision"]["reason_code"] == "phrase_mismatch"
    W.heard = None  # one retry, then the right digits: granted
    ch, h, face = run_face(client, "login", "alice")
    W.heard = "000000"
    assert say(client, ch, h, 0).json()["retry_same_index"]
    W.heard = None
    assert say(client, ch, h, 0).json()["decision"]["granted"]
    W.heard, W.voice_real = None, config.VOICE_REAL_MIN / 10
    d = login(client, "alice")["decision"]
    assert d["verdict"] == "SPOOF DETECTED" and d["reason_code"] == "spoof_voice"


def test_lockout_after_five_failures(client):
    enroll(client, "alice", person=0)
    W.person = W.speaker = 1
    for _ in range(5):
        assert not login(client, "alice")["decision"]["granted"]
    r = client.post("/api/challenge", json={"mode": "login", "username": "alice"})
    assert r.status_code == 429
    e = r.json()["error"]
    assert e["code"] == "locked_out" and e["retry_after"] >= 1 and r.headers["Retry-After"]


def test_duplicate_face_and_taken_name(client):
    enroll(client, "alice", person=0)
    assert client.post("/api/challenge", json={"mode": "enroll", "username": "ALICE"}).json()["error"]["code"] == \
        "username_taken"
    W.person = W.speaker = 0
    r = client.post("/api/challenge", json={"mode": "enroll", "username": "bob"})
    h = {"X-Challenge": r.json()["token"]}
    client.post("/api/attempt/baseline", headers=h, files=files(frame(), frame(), frame()))
    for i, a in enumerate(r.json()["actions"]):
        kw = ACTION_FRAME[a]
        client.post(f"/api/attempt/step/{i}", headers=h, files=files(frame(**kw), frame(**kw), frame(**kw)))
    r = client.post("/api/attempt/face", headers=h)
    assert r.status_code == 409 and r.json()["error"]["code"] == "duplicate_face"
    assert '"alice"' in r.json()["error"]["message"]  # tells the person which account they already have


def test_error_codes(client):
    enroll(client, "alice", person=0)
    assert client.post("/api/attempt/face").json()["error"]["code"] == "invalid_challenge"
    assert client.post("/api/attempt/face", headers={"X-Challenge": "a.b"}).status_code == 401
    assert client.post("/api/challenge", json={"mode": "login", "username": "x"}).status_code == 400
    assert client.post("/api/challenge", content=b"nope").status_code == 400
    ch = client.post("/api/challenge", json={"mode": "login", "username": "alice"}).json()
    h = {"X-Challenge": ch["token"]}
    assert client.post("/api/attempt/step/0", headers=h, files=files(frame())).json()["error"]["code"] == "out_of_order"
    r = client.post("/api/attempt/baseline", headers=h, files=[("frames", ("x.png", b"\x89PNG....", "image/png"))] * 3)
    assert r.status_code == 400
    r = client.post("/api/attempt/baseline", headers=h, files=files(frame(ear=0.0), frame(ear=0.0), frame(ear=0.0)))
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_face"
    big = np.zeros((1400, 1400, 3), np.uint8)
    r = client.post("/api/attempt/baseline", headers=h, files=files(*[cv2.imencode(".jpg", big)[1].tobytes()] * 3))
    assert r.status_code == 413
    assert client.get("/api/health", headers={"Origin": "http://evil.example"}).status_code == 403


def test_ip_rate_limit(client):
    client.engine.limiter.ip_per_minute = 12
    codes = [client.post("/api/challenge", json={"mode": "enroll", "username": f"u{i:02d}"}).status_code
             for i in range(13)]
    assert codes[:12] == [200] * 12 and codes[12] == 429


def test_steps_inside_an_attempt_do_not_hit_the_ip_limit(client):
    """A full enrollment followed by a login must never be cut off by the per-IP limit."""
    client.engine.limiter.ip_per_minute = 3
    enroll(client, "alice", person=0)
    assert login(client, "alice")["decision"]["granted"]


def test_unknown_user_login_is_told_immediately(client):
    r = client.post("/api/challenge", json={"mode": "login", "username": "nobody"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_user"
    assert "nobody" in r.json()["error"]["message"]


def test_failed_enrollment_leaves_no_name_behind(client):
    W.person = W.speaker = 0
    W.heard = "000000"  # every phrase misheard: the enrollment fails at the voice step
    ch, h, face = run_face(client, "enroll", "carol")
    for _ in range(config.PHRASE_RETRIES + 1):
        r = say(client, ch, h, 0).json()
    assert r["decision"]["verdict"] == "ENROLLMENT FAILED"
    assert not client.engine.store.exists("carol")
    W.heard = None
    out = enroll(client, "carol", person=0)  # the same name can be used right away
    assert out["decision"]["verdict"] == "ENROLLED"


def test_same_person_can_re_enroll_and_replace(client):
    enroll(client, "alice", person=0)
    old = client.engine.store.all_templates()["alice"][1].copy()
    r = client.post("/api/challenge", json={"mode": "enroll", "username": "alice"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "username_taken"
    W.person = W.speaker = 0
    ch = client.post("/api/challenge", json={"mode": "enroll", "username": "alice", "replace": True}).json()
    assert ch["replaces_existing"] is True
    h = {"X-Challenge": ch["token"]}
    client.post("/api/attempt/baseline", headers=h, files=files(frame(), frame(), frame()))
    for i, a in enumerate(ch["actions"]):
        kw = ACTION_FRAME[a]
        client.post(f"/api/attempt/step/{i}", headers=h, files=files(frame(**kw), frame(**kw), frame(**kw)))
    assert client.post("/api/attempt/face", headers=h).json()["liveness"]["passed"]
    for i in range(3):
        r = say(client, ch, h, i).json()
    assert r["decision"]["verdict"] == "ENROLLED" and "replaced" in r["decision"]["reason"]
    assert client.engine.store.count() == 1
    assert login(client, "alice")["decision"]["granted"]
    assert old.shape == client.engine.store.all_templates()["alice"][1].shape


def test_other_person_cannot_replace_an_enrollment(client):
    enroll(client, "alice", person=0)
    before = client.engine.store.all_templates()["alice"][0].copy()
    W.person = W.speaker = 1  # a different face
    ch = client.post("/api/challenge", json={"mode": "enroll", "username": "alice", "replace": True}).json()
    h = {"X-Challenge": ch["token"]}
    client.post("/api/attempt/baseline", headers=h, files=files(frame(), frame(), frame()))
    for i, a in enumerate(ch["actions"]):
        kw = ACTION_FRAME[a]
        client.post(f"/api/attempt/step/{i}", headers=h, files=files(frame(**kw), frame(**kw), frame(**kw)))
    r = client.post("/api/attempt/face", headers=h)
    assert r.status_code == 409 and r.json()["error"]["code"] == "not_same_person"
    assert np.allclose(client.engine.store.all_templates()["alice"][0], before)


def test_same_face_but_other_voice_cannot_replace(client):
    enroll(client, "alice", person=0)
    W.person, W.speaker = 0, 1  # alice's face (e.g. a twin or a spoof) but someone else's voice
    ch = client.post("/api/challenge", json={"mode": "enroll", "username": "alice", "replace": True}).json()
    h = {"X-Challenge": ch["token"]}
    client.post("/api/attempt/baseline", headers=h, files=files(frame(), frame(), frame()))
    for i, a in enumerate(ch["actions"]):
        kw = ACTION_FRAME[a]
        client.post(f"/api/attempt/step/{i}", headers=h, files=files(frame(**kw), frame(**kw), frame(**kw)))
    assert client.post("/api/attempt/face", headers=h).json()["liveness"]["passed"]
    r = say(client, ch, h, 0).json()
    assert r["decision"]["verdict"] == "ENROLLMENT FAILED" and r["decision"]["reason_code"] == "not_same_person"
    W.speaker = 0
    assert login(client, "alice")["decision"]["granted"]  # the original enrollment is untouched


def test_browser_flags_are_ignored(client):
    """A client claiming every check passed via hints still fails when the frames show no action."""
    enroll(client, "alice", person=0)
    ch = client.post("/api/challenge", json={"mode": "login", "username": "alice"}).json()
    h = {"X-Challenge": ch["token"]}
    client.post("/api/attempt/baseline", headers=h, files=files(frame(), frame(), frame()))
    hints = '{"passed": true, "yaw": 40, "pitch": 30, "ear": 0.01, "liveness": true}'
    r = client.post("/api/attempt/step/0", headers=h, data={"hints": hints}, files=files(frame(), frame(), frame()))
    assert r.json()["passed"] is False


def test_lookalike_not_blocked_by_duplicate_check(client):
    """cos 0.55 is above the login threshold (0.5) but below the strict duplicate threshold (0.6)."""
    enroll(client, "alice", person=0)
    out = enroll(client, "alicetwin", person=2)
    assert out["enroll"]["enrolled"]


def test_scoreboard_adds_up(client):
    """Live scoreboard: every log-in ends as exactly one of granted / denied / spoof; enrollments are kept apart."""
    enroll(client, "alice", person=0)
    assert login(client, "alice")["decision"]["granted"]            # granted
    W.person = W.speaker = 1
    assert not login(client, "alice")["decision"]["granted"]        # denied (wrong person)
    W.person = W.speaker = 0
    W.flat = True
    login(client, "alice")                                          # spoof (flat photo)
    W.flat = False
    W.person = W.speaker = 2
    W.heard = "000000"                                              # a failed enrollment must not change the log-in counts
    ch, h, face = run_face(client, "enroll", "carol")
    for _ in range(config.PHRASE_RETRIES + 1):
        say(client, ch, h, 0)
    W.heard = None
    s = client.get("/api/stats").json()
    assert s["attempts"] == 3 and s["granted"] == 1 and s["denied"] == 1 and s["spoof_detected"] == 1
    assert s["attempts"] == s["granted"] + s["denied"] + s["spoof_detected"]
