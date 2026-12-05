"""Re-extract ECAPA voice embeddings from SHORT (3 s) windows of the VoxCeleb2 clips of the dev + test identities.

The app's spoken phrase (6 digits) is about 3 s long, while the stored study embeddings use up to 10 s of audio.
This cache lets eval/evaluate.py measure the voice factor at the app's utterance length.
Usage:  python eval/extract_short_voice.py            (dev + test, clean -> eval/cache/voice_3s.npz)
        python eval/extract_short_voice.py --snr 5    (test only, white noise at 5 dB -> voice_3s_snr5.npz)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from dualkey.voice import VoiceEngine  # noqa: E402

EMB = Path(r"C:\fvf\face_voice_fusion\embeddings\clean.npz")
RAW = Path(r"C:\fvf\vox2_test")
SPLIT = Path(r"C:\Users\unico\OneDrive\Desktop\face_voice_fusion_purple\results\clean\split.json")
OFFSET_S, LEN_S = 0.5, 3.0


def load_audio(path: Path) -> np.ndarray:
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-ss", str(OFFSET_S), "-i", str(path),
           "-t", str(LEN_S), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def add_noise(wav: np.ndarray, snr_db: float, rng) -> np.ndarray:
    noise = rng.standard_normal(len(wav)).astype(np.float32)
    p_sig = float(np.mean(wav ** 2)) + 1e-12
    scale = np.sqrt(p_sig / (float(np.mean(noise ** 2)) * 10 ** (snr_db / 10)))
    out = wav + scale * noise
    peak = float(np.max(np.abs(out)))
    return (out / peak * 0.99 if peak > 1 else out).astype(np.float32)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=None)
    args = ap.parse_args()
    d = np.load(EMB, allow_pickle=True)
    split = json.loads(SPLIT.read_text())
    ids = split["test"] if args.snr is not None else split["dev"] + split["test"]
    keep = np.flatnonzero(np.isin(d["identity"], ids))
    rng = np.random.default_rng(0)
    eng = VoiceEngine()
    out = np.zeros((len(keep), 192), np.float32)
    ok = np.zeros(len(keep), bool)
    t0 = time.time()
    for n, i in enumerate(keep):
        sid = str(d["sample_id"][i])
        src = next((p for p in [RAW / "aac" / f"{sid}.m4a", RAW / "mp4" / f"{sid}.mp4"] if p.exists()), None)
        if src is None:
            continue
        wav = load_audio(src)
        if args.snr is not None:
            wav = add_noise(wav, args.snr, rng)
        e = eng.embed(wav)
        if e is not None:
            out[n], ok[n] = e, True
        if n % 200 == 0:
            print(f"{n}/{len(keep)} {time.time() - t0:.0f}s", flush=True)
    name = "voice_3s.npz" if args.snr is None else f"voice_3s_snr{args.snr:g}.npz"
    np.savez(ROOT / "eval" / "cache" / name, voice=out, ok=ok, sample_id=d["sample_id"][keep],
             identity=d["identity"][keep], session=d["session"][keep],
             meta=json.dumps({"offset_s": OFFSET_S, "len_s": LEN_S, "model": "ecapa", "snr_db": args.snr}))
    print("done", ok.sum(), "of", len(keep))


if __name__ == "__main__":
    main()
