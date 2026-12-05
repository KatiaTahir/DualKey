"""Calibrate the anti-spoofing cut-offs on DEV identities (real VoxCeleb2 media) and simulated attacks.

Writes eval/pad_calibration.json. The chosen values are copied into backend/dualkey/config.py by hand (they are
not read at runtime, so a changed calibration is a reviewed code change).

* AASIST real-speech probability: VoxCeleb2 interview audio is far from AASIST's ASVspoof2019 training domain,
  so the model's own 0.5 rule rejects most genuine speech. The cut-off is set so that 95% of genuine DEV speech
  passes; the share of Windows text-to-speech clips it still catches is reported.
* Moiré ratio / MiniFASNet texture / glare on genuine DEV frames vs simulated screen and print recaptures.
Usage: python eval/calibrate_pad.py
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
sys.path.insert(0, str(HERE))
import attacks as A  # noqa: E402
from dualkey.face import FaceEngine  # noqa: E402
from dualkey.pad import PadEngine, glare_score, moire_ratio  # noqa: E402

RAW = Path(r"C:\fvf\vox2_test")
SPLIT = Path(r"C:\Users\unico\OneDrive\Desktop\face_voice_fusion_purple\results\clean\split.json")
REAL_PASS = 0.95


def load_audio(p, sec=4.0, off=0.5):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-ss", str(off), "-i", str(p), "-t", str(sec),
           "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def pct(x):
    return {f"p{q}": float(np.percentile(x, q)) for q in (1, 5, 25, 50, 75, 95, 99)} | {"n": len(x)}


def main(n_audio=200, n_tts=20, n_frames=120):
    dev = set(json.loads(SPLIT.read_text())["dev"])
    rng = np.random.default_rng(0)
    pad, face = PadEngine(load_whisper=False), FaceEngine()
    out = {}

    auds = [a for a in sorted(glob.glob(str(RAW / "aac" / "*" / "*" / "*.m4a"))) if Path(a).parts[-3] in dev]
    real = np.array([pad.voice_real_prob(load_audio(auds[k])) for k in rng.choice(len(auds), n_audio, replace=False)])
    tmp = Path(tempfile.mkdtemp(prefix="dk_cal_"))
    try:
        tts = [pad.voice_real_prob(x) for x in
               (A.tts_digits("".join(map(str, rng.integers(0, 10, 6))), tmp) for _ in range(n_tts)) if x is not None]
    finally:
        tmp.rmdir()
    thr = float(np.quantile(real, 1 - REAL_PASS))
    out["aasist"] = {"genuine_dev": pct(real), "tts": pct(np.array(tts)) if tts else None,
                     "threshold_95pct_genuine_pass": thr,
                     "genuine_pass_at_threshold": float((real >= thr).mean()),
                     "tts_caught_at_threshold": float((np.array(tts) < thr).mean()) if tts else None,
                     "genuine_pass_at_0.5": float((real >= 0.5).mean()),
                     "tts_caught_at_0.5": float((np.array(tts) < 0.5).mean()) if tts else None}

    vids = [v for v in sorted(glob.glob(str(RAW / "mp4" / "*" / "*" / "*.mp4"))) if Path(v).parts[-3] in dev]
    rows = {"real": [], "screen": [], "print": []}
    for k in rng.choice(len(vids), n_frames, replace=False):
        cap = cv2.VideoCapture(vids[k])
        ok, f = cap.read()
        cap.release()
        if not ok:
            continue
        real_img = A.jpeg(A.to_webcam_canvas(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        for name, img in (("real", real_img), ("screen", A.screen_recapture(real_img, rng)),
                          ("print", A.printed_photo(real_img, rng))):
            o = face.observe(img)
            if o.ok:
                rows[name].append((pad.face_real_prob(img, o.box), moire_ratio(img, o.box), glare_score(img, o.box)))
            else:
                rows[name].append((np.nan, np.nan, np.nan))
    out["face"] = {}
    for name, r in rows.items():
        a = np.array(r, float)
        ok = ~np.isnan(a[:, 0])
        out["face"][name] = {"n": len(a), "face_found": int(ok.sum()), "texture": pct(a[ok, 0]),
                             "moire_ratio": pct(a[ok, 1]), "glare": pct(a[ok, 2])}
    (HERE / "pad_calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["aasist"], indent=1))
    for n, v in out["face"].items():
        print(n, v["face_found"], "texture p5/p50", round(v["texture"]["p5"], 3), round(v["texture"]["p50"], 3),
              "moire p50/p95/p99", round(v["moire_ratio"]["p50"], 1), round(v["moire_ratio"]["p95"], 1),
              round(v["moire_ratio"]["p99"], 1), "glare p99", round(v["glare"]["p99"], 3))


if __name__ == "__main__":
    os.environ.setdefault("DUALKEY_DATA_DIR", tempfile.mkdtemp(prefix="dualkey_cal_"))
    main()
