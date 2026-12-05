"""Optional: compare ArcFace (InsightFace buffalo_l w600k_r50, ONNX) with the deployed FaceNet on the same clips.

LICENSE: the InsightFace pretrained models are released for NON-COMMERCIAL RESEARCH use only. The ONNX file is
not shipped with DualKey; pass its path with --onnx.

Protocol: the same 3 frames per clip as the study (evenly spaced, skipping the first/last), MTCNN 5-point
landmarks, similarity-aligned to the standard 112x112 ArcFace template, mean of the 3 frame embeddings.
Then evaluate.py's protocol: thresholds tuned on DEV (balanced profile), FRR/FAR reported on TEST, with a paired
identity bootstrap of the FRR difference. DualKey switches only if ArcFace is measurably better (the 95% CI of
FRR(FaceNet) - FRR(ArcFace) excludes 0) - the decision is written to eval/cache/arcface_compare.json.

Usage: python eval/arcface_compare.py --onnx path\\to\\w600k_r50.onnx
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402

RAW = Path(r"C:\fvf\vox2_test")
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655],
                     [70.7299, 92.2041]], np.float32)


def read_frames(path, n=3):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in np.linspace(0, max(total - 1, 0), n + 2)[1:-1].astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def darken(img, rng, brightness=0.3):
    """Same degradation as the study's dark condition: x0.3 brightness + sensor noise std 8*(1-0.3)."""
    out = img.astype(np.float32) * brightness + rng.normal(0, 8.0 * (1 - brightness), img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def extract(onnx_path, rows, sample_ids, dark=False):
    import onnxruntime as ort
    from facenet_pytorch import MTCNN
    from PIL import Image
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    mtcnn = MTCNN(select_largest=True, device="cpu")
    out = np.zeros((len(rows), 512), np.float32)
    found = np.zeros(len(rows), bool)
    t0 = time.time()
    rng = np.random.default_rng(0)
    for n, sid in enumerate(sample_ids):
        crops = []
        for img in read_frames(RAW / "mp4" / f"{sid}.mp4"):
            if dark:
                img = darken(img, rng)
            boxes, probs, pts = mtcnn.detect(Image.fromarray(img), landmarks=True)
            if boxes is None:
                continue
            i = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
            M, _ = cv2.estimateAffinePartial2D(pts[i].astype(np.float32), TEMPLATE, method=cv2.LMEDS)
            crops.append(cv2.warpAffine(img, M, (112, 112), borderValue=0.0))
        if not crops:
            continue
        blob = ((np.stack(crops).astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)
        e = sess.run(None, {name: blob})[0]
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        out[n] = ev.l2n(e.mean(0))
        found[n] = True
        if n % 250 == 0:
            print(f"{n}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    return out, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--dark", action="store_true", help="only extract dark-condition TEST embeddings and exit")
    args = ap.parse_args()
    split = json.loads(ev.SPLIT.read_text())
    if args.dark:
        c = np.load(ev.EMB / "clean.npz", allow_pickle=True)
        rows = np.flatnonzero(np.isin(c["identity"], split["test"]))
        face, found = extract(args.onnx, rows, c["sample_id"][rows], dark=True)
        np.savez(HERE / "cache" / "arcface_faces_dark.npz", face=face, found=found, rows=rows)
        print("dark done", int(found.sum()), "of", len(rows))
        return
    sets, v3 = ev.load_sets(HERE / "cache" / "voice_3s.npz")
    c = sets["clean"]
    n_all = len(c["identity"])
    cache = HERE / "cache" / "arcface_faces.npz"
    rows = np.flatnonzero(np.isin(c["identity"], split["dev"] + split["test"]))
    if cache.exists():
        d = np.load(cache)
        arc_rows, found = d["face"], d["found"]
    else:
        arc_rows, found = extract(args.onnx, rows, c["sample_id"][rows])
        np.savez(cache, face=arc_rows, found=found, rows=rows)
    arc = np.zeros_like(c["face"])
    arc[rows] = arc_rows
    voice = np.zeros_like(c["voice"])
    usable = np.zeros(n_all, bool)
    voice[v3["rows"]] = v3["voice"]
    usable[v3["rows"]] = v3["ok"]
    usable[rows] &= found
    cap = ev.PROFILES["balanced"]
    result = {"license": "InsightFace pretrained models: non-commercial research use only",
              "model": "buffalo_l w600k_r50 (ONNX), MTCNN 5-point alignment, 112x112",
              "clips_with_face": int(found.sum()), "clips": int(len(rows)), "profile": "balanced"}
    accs = {}
    for model, faces in (("facenet", c["face"]), ("arcface", arc)):
        _, en, pr, lab = ev.protocol(c["identity"], c["session"], c["sample_id"], split["dev"], usable)
        F, V = ev.score_mats(faces, voice, en, pr)
        m, per, _ = ev.tune(F, V, lab, cap)
        tf, tv = per[m]["face_threshold"], per[m]["voice_threshold"]
        ids, en, pr, lab = ev.protocol(c["identity"], c["session"], c["sample_id"], split["test"], usable)
        F, V = ev.score_mats(faces, voice, en, pr)
        acc = ev.accept(F, V, tf, tv, m)
        far, frr, kfa, nimp, kfr, ngen = ev.rates(acc, lab)
        accs[model] = (acc, lab, len(ids))
        result[model] = {"face_threshold": tf, "voice_threshold": tv, "margin": m, "test_far": far, "test_frr": frr,
                         "false_accepts": kfa, "false_rejects": kfr, "genuine": ngen, "impostor": nimp,
                         "face_only_test_eer": ev.eer(F, lab)[0]}
    (a1, lab, n_ids), (a2, _, _) = accs["facenet"], accs["arcface"]
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(args.boot):
        cnt = rng.multinomial(n_ids, np.full(n_ids, 1 / n_ids))
        diffs.append(ev.rates(a1, lab, cnt)[1] - ev.rates(a2, lab, cnt)[1])
    lo, hi = float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))
    better = lo > 0 and result["arcface"]["test_far"] <= result["facenet"]["test_far"]
    result["frr_difference_facenet_minus_arcface"] = {"observed": result["facenet"]["test_frr"] -
                                                      result["arcface"]["test_frr"], "ci95": [lo, hi]}
    result["decision"] = "switch to ArcFace" if better else "keep FaceNet"
    result["note"] = (
        f"Same clips, same protocol (balanced profile, tuned on DEV). TEST AND-rule FRR: FaceNet "
        f"{100 * result['facenet']['test_frr']:.2f}% vs ArcFace {100 * result['arcface']['test_frr']:.2f}% "
        f"(difference 95% CI {100 * lo:.2f} to {100 * hi:.2f} pp); TEST FAR: FaceNet "
        f"{100 * result['facenet']['test_far']:.3f}% vs ArcFace {100 * result['arcface']['test_far']:.3f}%. "
        f"Face-only TEST EER: FaceNet {100 * result['facenet']['face_only_test_eer']:.2f}% vs ArcFace "
        f"{100 * result['arcface']['face_only_test_eer']:.2f}%. Decision: {result['decision']}. "
        "ArcFace weights are licensed for non-commercial research only.")
    (HERE / "cache" / "arcface_compare.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(result["note"])


if __name__ == "__main__":
    main()
