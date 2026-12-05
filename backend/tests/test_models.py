"""Tests with the real models and real VoxCeleb2 media. Skipped automatically if the data folder is missing."""
import glob
import io
import subprocess
import sys
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

from dualkey.config import ROOT

sys.path.insert(0, str(ROOT / "eval"))
VOX = Path(r"C:\fvf\vox2_test")
EMB = Path(r"C:\fvf\face_voice_fusion\embeddings\clean.npz")
pytestmark = pytest.mark.skipif(not VOX.exists() or not EMB.exists(), reason="VoxCeleb2 data not available")


@pytest.fixture(scope="module")
def engines():
    from dualkey.face import FaceEngine
    from dualkey.pad import PadEngine
    from dualkey.voice import VoiceEngine
    return FaceEngine(), VoiceEngine(), PadEngine()


def first_frame(i=0):
    v = sorted(glob.glob(str(VOX / "mp4" / "*" / "*" / "*.mp4")))[i]
    cap = cv2.VideoCapture(v)
    ok, f = cap.read()
    cap.release()
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def load_audio(path, seconds=10.0):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path), "-t", str(seconds), "-vn",
           "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def test_pad_hashes_pinned():
    from dualkey.pad import verify_hashes
    verify_hashes()


def test_pose_sign_flips_with_mirror(engines):
    face = engines[0]
    for i in (0, 40, 80):
        img = first_frame(i)
        a, b = face.observe(img), face.observe(np.ascontiguousarray(img[:, ::-1]))
        assert a.ok and b.ok
        assert np.sign(a.yaw) == -np.sign(b.yaw) or abs(a.yaw) < 2
        assert abs(a.pitch - b.pitch) < 4
        # nose moves to image right <=> yaw > 0 (user's left)
        assert np.sign(a.nose_ab[0]) == np.sign(a.yaw) or abs(a.yaw) < 2


def test_face_embedding_matches_evaluation(engines):
    """The app's face pipeline gives the same embedding space as the evaluation for the deployed model."""
    face = engines[0]
    d = np.load(EMB, allow_pickle=True)
    if face.model == "arcface":
        a = np.load(ROOT / "eval" / "cache" / "arcface_faces.npz")
        ref = np.zeros_like(d["face"])
        ref[a["rows"]] = a["face"]
        i = int(a["rows"][0])
    else:
        ref, i = d["face"], 0
    v = sorted(glob.glob(str(VOX / "mp4" / "*" / "*" / "*.mp4")))
    v = next(p for p in v if Path(p).relative_to(VOX / "mp4").with_suffix("").as_posix() == str(d["sample_id"][i]))
    cap = cv2.VideoCapture(v)
    ok, f = cap.read()
    cap.release()
    e = face.embed_image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    same = float(e @ ref[i])
    other_rows = [j for j in np.flatnonzero(d["identity"] != d["identity"][i]) if np.any(ref[j])][:50]
    other = max(float(e @ ref[j]) for j in other_rows)
    assert same > 0.6 and other < same - 0.2, (same, other)


def test_voice_embedding_matches_study(engines):
    voice = engines[1]
    d = np.load(EMB, allow_pickle=True)
    sid = str(d["sample_id"][0])
    e = voice.embed(load_audio(VOX / "aac" / f"{sid}.m4a"))
    assert float(e @ d["voice"][0]) > 0.999          # identical pipeline to the evaluation


def test_wav_decode_roundtrip():
    from dualkey.voice import decode_wav
    x = (0.5 * np.sin(np.arange(16000) / 10)).astype(np.float32)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    y = decode_wav(buf.getvalue())
    assert abs(len(y) - 16000 // 3) < 5            # resampled 48 kHz -> 16 kHz


def test_moire_and_texture_react_to_screen(engines):
    import attacks as A
    face, _, pad = engines
    from dualkey.pad import moire_score
    rng = np.random.default_rng(0)
    real = A.jpeg(A.to_webcam_canvas(first_frame(0)))
    scr = A.screen_recapture(real, rng, zoom=2.5, angle=3)
    o_r, o_s = face.observe(real), face.observe(scr)
    assert o_r.ok
    if o_s.ok:
        assert moire_score(scr, o_s.box) > moire_score(real, o_r.box)


def test_whisper_reads_digits(engines, tmp_path):
    import attacks as A
    pad = engines[2]
    tts = A.tts_digits("729416", tmp_path)
    if tts is None:
        pytest.skip("Windows speech synthesis not available")
    from dualkey.pad import edit_distance
    assert edit_distance(pad.heard_digits(tts), "729416") <= 1


def test_engine_loads_and_warms_up(tmp_path):
    """The real startup path (load every model + warm-up) must succeed, or the server fails closed."""
    from dualkey.engine import Engine
    from dualkey.store import TemplateStore
    eng = Engine(store=TemplateStore(db_path=tmp_path / "w.sqlite3", key=b"w" * 32))
    assert eng.ready and eng.load_error is None and all(eng.models.values())
    assert eng.health()["status"] == "ok"
