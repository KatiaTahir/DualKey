"""Server-side latency on this CPU, using the same Engine code as the app (models pre-warmed).

Drives bona fide VoxCeleb2 clips through baseline -> 4 steps -> face phase -> voice phase and times every call.
"Verification time" = face phase + voice phase: the work left after the user finishes the last action and the
phrase. The voice clip is VoxCeleb2 speech (not the digits), so the decision is a phrase mismatch; all three voice
models (whisper, AASIST, ECAPA) still run in full, which is what is timed.
Usage: python eval/perf_check.py [--runs 5]   -> prints a table and writes eval/perf.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("DUALKEY_DATA_DIR", tempfile.mkdtemp(prefix="dualkey_perf_"))
import spoof_check as S  # noqa: E402  (sets up sys.path)
from attacks import wav_bytes  # noqa: E402
from dualkey.engine import Engine  # noqa: E402
from dualkey.store import TemplateStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()
    eng = Engine(store=TemplateStore(db_path=Path(os.environ["DUALKEY_DATA_DIR"]) / "p.sqlite3", key=os.urandom(32)))
    eng.limiter.user_failures = 10 ** 6
    rng = np.random.default_rng(3)
    vids = sorted(glob.glob(str(S.RAW / "mp4" / "*" / "*" / "*.mp4")))
    auds = sorted(glob.glob(str(S.RAW / "aac" / "*" / "*" / "*.m4a")))
    rows = []
    for k in rng.permutation(len(vids)):
        if len(rows) >= args.runs:
            break
        frames = [S.A.to_webcam_canvas(f) for f in S.read_video(vids[k], max_frames=200)]
        base, found = S.plan_from_video(eng, frames)
        actions = S.choose_actions(found, rng) if base else None
        if actions is None:
            continue
        _, att = eng.book.issue("login", "perf")
        att.actions = actions
        t = {}
        t0 = time.perf_counter()
        b = eng.baseline(att, [S.enc(frames[i]) for i in base])
        t["baseline_ms"] = (time.perf_counter() - t0) * 1000
        if not b["ok"]:
            eng.book.burn(att)
            continue
        steps = []
        ok = True
        for i, a in enumerate(actions):
            t0 = time.perf_counter()
            r = eng.step(att, i, [S.enc(frames[j]) for j in found[a]])
            steps.append((time.perf_counter() - t0) * 1000)
            ok &= r["passed"]
            if not r["passed"]:
                break
        t["step_ms_mean"] = float(np.mean(steps))
        if not ok:
            if att.stage != "done":
                eng.book.burn(att)
            continue
        t0 = time.perf_counter()
        f = eng.face_phase(att)
        t["face_phase_ms"] = (time.perf_counter() - t0) * 1000
        if not f["liveness"]["passed"]:
            continue
        wav = S.load_audio(auds[rng.integers(len(auds))], seconds=3.5, offset=0.5)
        t0 = time.perf_counter()
        eng.voice_phase(att, wav_bytes(wav), 0)
        t["voice_phase_ms"] = (time.perf_counter() - t0) * 1000
        t["verification_ms"] = t["face_phase_ms"] + t["voice_phase_ms"]
        rows.append({k2: round(v, 1) for k2, v in t.items()})
        print(rows[-1], flush=True)
    summary = {k2: round(float(np.median([r[k2] for r in rows])), 1) for k2 in rows[0]} if rows else {}
    out = {"runs": rows, "median": summary, "cpu_threads": os.cpu_count(), "target_verification_ms": 2500}
    (HERE / "perf.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("median", summary)


if __name__ == "__main__":
    main()
