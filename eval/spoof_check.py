"""Spoof test harness: runs the app's real liveness + PAD pipeline (the same Engine code the server uses) on
bona fide and attack media and writes eval/spoof_tests.md + eval/spoof_results.json.

Sources, and how each result is labelled:
* "real video (VoxCeleb2)": genuine interview video frames. Real people, but not webcam captures.
* "simulated": attacks synthesised from those frames (eval/attacks.py): screen replay with moiré, a printed photo
  tilted in 3-D, a static image sequence, a glossy photo with glare, a loudspeaker replay of the user's recorded
  voice, and Windows text-to-speech reading the right digits. NOT physical attacks.
* "real (user-supplied)": files passed on the command line, e.g. your own printed-photo or phone-replay recordings:
      python eval/spoof_check.py --video my_phone_replay.mp4 --label "phone replay, iPhone 13"
      python eval/spoof_check.py --image printed_photo.jpg --label "A4 laser print"
      python eval/spoof_check.py --audio replay.wav --expect 729416 --label "voice replay from phone"
  (results are appended to eval/spoof_results.json and the report is regenerated)

Usage: python eval/spoof_check.py [--clips 12]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
sys.path.insert(0, str(HERE))
os.environ.setdefault("DUALKEY_DATA_DIR", tempfile.mkdtemp(prefix="dualkey_spoof_"))   # never the real store

import attacks as A  # noqa: E402
from dualkey import config  # noqa: E402
from dualkey.engine import ApiError, Engine  # noqa: E402
from dualkey.liveness import frame_passes  # noqa: E402
from dualkey.store import TemplateStore  # noqa: E402

RAW = Path(r"C:\fvf\vox2_test")
RESULTS = HERE / "spoof_results.json"
POSES = ("turn_left", "turn_right", "look_up", "look_down")


# ----------------------------------------------------------------------------------------- helpers
def read_video(path, max_frames=240, step=1):
    cap = cv2.VideoCapture(str(path))
    out = []
    i = 0
    while len(out) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return out


def enc(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()


def load_audio(path, seconds=None, offset=0.0):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-ss", str(offset), "-i", str(path)]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32).copy()


def plan_from_video(eng, frames):
    """Find, in a real video, a frontal baseline burst and bursts that show each action (as the app would capture
    them). Returns (baseline_idx, {action: idx triple}) using server measurements only. Frames are measured after
    the same JPEG round-trip the server sees, so the plan matches what the server will measure."""
    from dualkey.engine import decode_jpeg
    from dualkey.face import quality
    decoded = [decode_jpeg(enc(f)) for f in frames]
    obs = [eng.face.observe(f) for f in decoded]
    ok = [o.ok for o in obs]
    triples = [(i, i + 1, i + 2) for i in range(len(frames) - 2) if ok[i] and ok[i + 1] and ok[i + 2]]
    base = None
    for t in triples:   # the app re-captures the baseline until its quality checks pass; pick such a burst
        if all(abs(obs[i].yaw) < 12 and abs(obs[i].pitch) < 12 and obs[i].ear > 0.2 for i in t) and not quality(decoded[t[0]], obs[t[0]])["issues"]:
            base = t
            break
    if base is None:
        return None, {}
    bsum = {"yaw": float(np.median([obs[i].yaw for i in base])), "pitch": float(np.median([obs[i].pitch for i in base])),
            "ear": float(np.median([obs[i].ear for i in base]))}
    found = {}
    for action in POSES + ("close_eyes",):
        for t in triples:
            if sum(frame_passes(action, bsum, obs[i]) for i in t) >= 2:
                found[action] = t
                break
    if "close_eyes" in found:
        c = found["close_eyes"][-1]
        for t in triples:
            if t[0] > c and sum(frame_passes("open_eyes", bsum, obs[i]) for i in t) >= 2:
                found["open_eyes"] = t
                break
        if "open_eyes" not in found:
            found.pop("close_eyes")
    return base, found


def choose_actions(found, rng):
    poses = [a for a in POSES if a in found]
    rng.shuffle(poses)
    if "close_eyes" in found and len(poses) >= 2:
        units = [[poses[0]], [poses[1]], ["close_eyes", "open_eyes"]]
        rng.shuffle(units)
        return [a for u in units for a in u]
    if len(poses) == 4:
        return poses
    return None


def passive_cues(eng, jpegs):
    """Passive anti-spoof cue values on the baseline burst, independent of whether the challenge was passed."""
    from dualkey.engine import decode_jpeg
    from dualkey.pad import glare_score, moire_score
    vals = []
    for j in jpegs:
        img = decode_jpeg(j)
        o = eng.face.observe(img)
        if o.ok:
            vals.append((eng.pad.face_real_prob(img, o.box), moire_score(img, o.box), glare_score(img, o.box)))
    if not vals:
        return None
    v = np.array(vals)
    return {"texture": round(float(v[:, 0].mean()), 3), "moire": round(float(np.median(v[:, 1])), 3),
            "glare": round(float(np.median(v[:, 2])), 3)}


def run_face(eng, actions, baseline_jpegs, step_jpegs, mode="login", user="probe"):
    """Drive the engine exactly like the HTTP routes do. Returns a result dict (plus the passive cue values)."""
    res = _run_face(eng, actions, baseline_jpegs, step_jpegs, mode, user)
    res["cues"] = passive_cues(eng, baseline_jpegs)
    return res


def _run_face(eng, actions, baseline_jpegs, step_jpegs, mode="login", user="probe"):
    _, att = eng.book.issue(mode, user)
    att.actions = list(actions)
    t0 = time.perf_counter()
    try:
        b = eng.baseline(att, baseline_jpegs)
        if not b["ok"]:
            return {"verdict": "REJECTED AT BASELINE", "stage": "baseline", "detail": b["message"], "passed": False}
        steps = []
        for i, a in enumerate(actions):
            r = eng.step(att, i, step_jpegs[a])
            if not r["passed"]:
                r = eng.step(att, i, step_jpegs[a])          # the app allows one retry
            steps.append({"action": a, "passed": r["passed"], "measured": r["measured"],
                          "geometry": r["geometry"]})
            if not r["passed"]:
                return {"verdict": r["decision"]["verdict"], "stage": f"step {i} ({a})", "passed": False,
                        "detail": r["message"], "steps": steps,
                        "reason": r["decision"]["reason"]}
        t1 = time.perf_counter()
        f = eng.face_phase(att)
        lv = f["liveness"]
        return {"verdict": lv["verdict"], "stage": "face", "passed": lv["passed"], "reason": lv["reason"],
                "checks": {c["key"]: {"passed": c["passed"], "score": c["score"], "threshold": c["threshold"]}
                           for c in lv["checks"]}, "steps": steps, "face_phase_ms": int((time.perf_counter() - t1) * 1000),
                "total_ms": int((time.perf_counter() - t0) * 1000)}
    except ApiError as e:
        return {"verdict": "REJECTED", "stage": "input", "passed": False, "reason": e.message, "code": e.code}
    finally:
        if att.stage != "done":
            eng.book.burn(att)


def voice_checks(eng, wav, expected):
    t0 = time.perf_counter()
    heard = eng.pad.heard_digits(wav)
    real = eng.pad.voice_real_prob(wav)
    emb = eng.voice.embed(wav)
    from dualkey.pad import edit_distance
    dist = edit_distance(heard, expected)
    return {"expected": expected, "heard": heard, "phrase_ok": dist <= config.PHRASE_MAX_ERRORS, "edit_distance": dist,
            "aasist_real_prob": round(real, 4), "synthetic_ok": real >= config.VOICE_REAL_MIN,
            "ms": int((time.perf_counter() - t0) * 1000), "emb": emb}


# ----------------------------------------------------------------------------------------- suites
def video_suite(eng, n_clips, rng):
    vids = sorted(glob.glob(str(RAW / "mp4" / "*" / "*" / "*.mp4")))
    order = rng.permutation(len(vids))
    rows, used = [], 0
    for k in order:
        if used >= n_clips:
            break
        frames = [A.to_webcam_canvas(f) for f in read_video(vids[k], max_frames=200)]
        if len(frames) < 30:
            continue
        base, found = plan_from_video(eng, frames)
        actions = choose_actions(found, rng) if base else None
        if actions is None:
            continue
        used += 1
        clip = str(Path(vids[k]).relative_to(RAW / "mp4"))
        jb = [enc(frames[i]) for i in base]
        js = {a: [enc(frames[i]) for i in found[a]] for a in actions}
        rows.append({"source": "real video (VoxCeleb2)", "attack": "none (bona fide)", "clip": clip,
                     "actions": actions, "expect": "LIVENESS CONFIRMED", **run_face(eng, actions, jb, js)})

        # simulated screen replay of the same video: same motion, screen moiré + glass + gamma
        srng = np.random.default_rng(int(k))
        params = dict(pitch=3, zoom=srng.uniform(2.2, 2.9), angle=srng.uniform(-4, 4))
        scr = lambda i: enc(A.screen_recapture(frames[i], np.random.default_rng(int(k) + i), **params))  # noqa: E731
        rows.append({"source": "simulated", "attack": "screen replay of a video (moiré)", "clip": clip,
                     "actions": actions, "expect": "SPOOF DETECTED",
                     **run_face(eng, actions, [scr(i) for i in base], {a: [scr(i) for i in found[a]] for a in actions})})

        # simulated printed photo held up and tilted for each pose (blink impossible -> attacker gets pose-only)
        photo = A.printed_photo(frames[base[1]], np.random.default_rng(int(k)))
        tilts = {"turn_left": (-25, 0), "turn_right": (25, 0), "look_up": (0, 20), "look_down": (0, -20)}
        pose_actions = list(POSES)
        rng.shuffle(pose_actions)
        jitter = lambda img, j: enc(A.jpeg(np.clip(img.astype(np.float32) + np.random.default_rng(j).normal(  # noqa: E731
            0, 2, img.shape), 0, 255).astype(np.uint8)))
        pb = [jitter(A.tilt(photo, *(np.random.default_rng(j).normal(0, 1.0, 2))), j) for j in range(3)]
        ps = {a: [jitter(A.tilt(photo, *tilts[a]), 10 + j) for j in range(3)] for a in pose_actions}
        rows.append({"source": "simulated", "attack": "printed photo tilted in 3-D", "clip": clip,
                     "actions": pose_actions, "expect": "SPOOF DETECTED / challenge failed",
                     **run_face(eng, pose_actions, pb, ps)})

        # same, but a clean digital photo (no print texture): isolates the 3-D geometry test
        clean = frames[base[1]]
        cb = [jitter(A.tilt(clean, *(np.random.default_rng(j).normal(0, 1.0, 2))), j) for j in range(3)]
        cs = {a: [jitter(A.tilt(clean, *tilts[a]), 20 + j) for j in range(3)] for a in pose_actions}
        rows.append({"source": "simulated", "attack": "flat photo (no print texture) tilted in 3-D", "clip": clip,
                     "actions": pose_actions, "expect": "SPOOF DETECTED / challenge failed",
                     **run_face(eng, pose_actions, cb, cs)})

        # static image sequence: the same frame for every capture
        still = enc(frames[base[1]])
        rows.append({"source": "simulated", "attack": "static image sequence (no pose change)", "clip": clip,
                     "actions": actions, "expect": "challenge failed",
                     **run_face(eng, actions, [still] * 3, {a: [still] * 3 for a in actions})})

        # glossy print with a strong specular reflection, otherwise replaying the real motion
        def glossy(i):
            img = frames[i].astype(np.float32)
            h, w = img.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            blob = np.exp(-(((xx - 0.5 * w) / (0.09 * w)) ** 2 + ((yy - 0.42 * h) / (0.07 * h)) ** 2))
            return enc(np.clip(img + 400 * blob[..., None], 0, 255).astype(np.uint8))
        rows.append({"source": "simulated", "attack": "glossy photo/screen with specular glare", "clip": clip,
                     "actions": actions, "expect": "SPOOF DETECTED",
                     **run_face(eng, actions, [glossy(i) for i in base], {a: [glossy(i) for i in found[a]]
                                                                         for a in actions})})
        print(f"  clip {used}/{n_clips}: {clip}  bona fide -> {rows[-6]['verdict']}", flush=True)
    return rows


def audio_suite(eng, rng, n=6):
    rows = []
    tmp = Path(tempfile.mkdtemp(prefix="dk_tts_"))
    try:
        auds = sorted(glob.glob(str(RAW / "aac" / "*" / "*" / "*.m4a")))
        for k in rng.choice(len(auds), n, replace=False):
            from dualkey.challenge import random_phrase
            expected = random_phrase().replace(" ", "")
            wav = load_audio(auds[k], seconds=4.0, offset=0.5)
            for attack, x in (("replay of the user's recorded speech (no digits)", wav),
                              ("replay through a phone loudspeaker (no digits)", A.loudspeaker_replay(wav, rng))):
                r = voice_checks(eng, x, expected)
                r.pop("emb")
                rows.append({"source": "simulated" if "loudspeaker" in attack else "real recording (VoxCeleb2)",
                             "attack": attack, "expect": "phrase mismatch", **r,
                             "passed": r["phrase_ok"] and r["synthetic_ok"]})
            tts = A.tts_digits(expected, tmp)
            if tts is not None:
                r = voice_checks(eng, tts, expected)
                spk = r.pop("emb")
                ref = eng.voice.embed(wav)
                r["voice_similarity_to_real_speaker"] = None if spk is None or ref is None else round(float(spk @ ref), 4)
                rows.append({"source": "simulated", "attack": "text-to-speech saying the RIGHT digits (Windows SAPI)",
                             "expect": "synthetic detected or voice mismatch", **r,
                             "passed": r["phrase_ok"] and r["synthetic_ok"]})
    finally:
        for p in tmp.glob("*"):
            p.unlink(missing_ok=True)
        tmp.rmdir()
    return rows


def user_suite(eng, args):
    rows = []
    label = args.label or "user-supplied"
    if args.image:
        img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
        s = 640 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
        still = enc(img)
        acts = ["turn_left", "close_eyes", "open_eyes", "look_up"]
        rows.append({"source": "real (user-supplied)", "attack": label, "file": Path(args.image).name,
                     "actions": acts, "expect": "SPOOF DETECTED / challenge failed",
                     **run_face(eng, acts, [still] * 3, {a: [still] * 3 for a in acts})})
    if args.video:
        frames = read_video(args.video, max_frames=300)
        frames = [cv2.resize(f, None, fx=640 / max(f.shape[:2]), fy=640 / max(f.shape[:2])) if max(f.shape[:2]) > 640
                  else f for f in frames]
        base, found = plan_from_video(eng, frames)
        acts = choose_actions(found, np.random.default_rng(0)) if base else None
        if acts is None:
            rows.append({"source": "real (user-supplied)", "attack": label, "file": Path(args.video).name,
                         "verdict": "challenge failed", "passed": False,
                         "reason": "the video never shows a frontal face plus 4 verifiable actions"})
        else:
            rows.append({"source": "real (user-supplied)", "attack": label, "file": Path(args.video).name,
                         "actions": acts, **run_face(eng, acts, [enc(frames[i]) for i in base],
                                                     {a: [enc(frames[i]) for i in found[a]] for a in acts})})
    if args.audio:
        r = voice_checks(eng, load_audio(args.audio), args.expect or "000000")
        r.pop("emb")
        rows.append({"source": "real (user-supplied)", "attack": label, "file": Path(args.audio).name, **r,
                     "passed": r["phrase_ok"] and r["synthetic_ok"]})
    return rows


# ----------------------------------------------------------------------------------------- report
def write_report(res):
    face = list(res["face"])
    voice = res["voice"]
    L = ["# DualKey spoof tests", "",
         f"Generated {res['generated']} by `eval/spoof_check.py`, using the server's own Engine code (same thresholds "
         "as the app). Every row is labelled with where its media came from:", "",
         "* **real video (VoxCeleb2)**: genuine people in interview video (not webcam captures).",
         "* **simulated**: an attack synthesised in software from those frames (`eval/attacks.py`). "
         "No physical print or second screen was used. Simulated results show that each check reacts to the "
         "artefact it targets; they are NOT evidence against real attacks.",
         "* **real (user-supplied)**: media you recorded yourself and passed on the command line.", "",
         "## Face liveness + anti-spoofing", "",
         "| Source | Attack | Actions | Expected | Result | Stage / reason |", "|---|---|---|---|---|---|"]
    for r in face:
        L.append(f"| {r['source']} | {r['attack']} | {' → '.join(r.get('actions', []))} | {r.get('expect', '')} | "
                 f"**{r['verdict']}** | {r.get('stage', '')}: {r.get('reason', r.get('detail', ''))} |")
    L += ["", "### Summary", "", "| Source | Attack | n | Rejected | Accepted as live |", "|---|---|---|---|---|"]
    groups = {}
    for r in face:
        groups.setdefault((r["source"], r["attack"]), []).append(r)
    for (src, att), rs in groups.items():
        acc = sum(1 for r in rs if r["passed"])
        L.append(f"| {src} | {att} | {len(rs)} | {len(rs) - acc} | {acc} |")
    L += ["", "### Which check fired (attack rows that reached the passive checks)", "",
          "| Attack | " + " | ".join(res["check_keys"]) + " |", "|---|" + "---|" * len(res["check_keys"])]
    for (src, att), rs in groups.items():
        cs = [r for r in rs if "checks" in r]
        if not cs:
            continue
        cells = []
        for k in res["check_keys"]:
            vals = [r["checks"][k] for r in cs if k in r["checks"]]
            cells.append("–" if not vals else f"{sum(not v['passed'] for v in vals)}/{len(vals)} failed")
        L.append(f"| {att} ({src}) | " + " | ".join(cells) + " |")
    L += ["", "### Passive cue values on the baseline frames (all rows, even when the challenge already failed)", "",
          f"Cut-offs: texture >= {config.TEXTURE_MIN}, moiré <= {config.MOIRE_MAX}, glare <= {config.GLARE_MAX}.", "",
          "| Source | Attack | n with face | texture mean (fail) | moiré median (fail) | glare median (fail) |",
          "|---|---|---|---|---|---|"]
    for (src, att), rs in groups.items():
        cs = [r["cues"] for r in rs if r.get("cues")]
        if not cs:
            L.append(f"| {src} | {att} | 0 | – | – | – |")
            continue
        t = [c["texture"] for c in cs]
        m = [c["moire"] for c in cs]
        g = [c["glare"] for c in cs]
        L.append(f"| {src} | {att} | {len(cs)} | {np.mean(t):.2f} ({sum(x < config.TEXTURE_MIN for x in t)}) | "
                 f"{np.median(m):.2f} ({sum(x > config.MOIRE_MAX for x in m)}) | "
                 f"{np.median(g):.3f} ({sum(x > config.GLARE_MAX for x in g)}) |")
    cal = HERE / "pad_calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text(encoding="utf-8"))
        a = c["aasist"]
        L += ["", "### Calibration (eval/calibrate_pad.py, DEV identities only)", "",
              f"* AASIST real-speech probability on {a['genuine_dev']['n']} genuine DEV clips: median "
              f"{a['genuine_dev']['p50']:.3f}, 5th percentile {a['genuine_dev']['p5']:.4f}. With the model's own 0.5 "
              f"rule only {100 * a['genuine_pass_at_0.5']:.0f}% of genuine speech would pass, so the deployed cut-off "
              f"is {config.VOICE_REAL_MIN} (95% of genuine DEV speech passes). At that cut-off "
              + (f"{100 * a['tts_caught_at_threshold']:.0f}% of {a['tts']['n']} Windows TTS clips are caught."
                 if a.get("tts") else "no TTS clips were available.")
              + " The AASIST gate is therefore an ADVISORY-strength screen (still required to pass). The main "
              "defences against replayed and synthetic voices are the random one-time digits and the ECAPA match "
              "against the enrolled voice.",
              "* Moiré peak/median ratio on genuine DEV frames: median "
              f"{c['face']['real']['moire_ratio']['p50']:.1f}, 99th percentile {c['face']['real']['moire_ratio']['p99']:.1f}; "
              f"simulated screen: median {c['face']['screen']['moire_ratio']['p50']:.1f}. Cut-off: ratio 40 (score 0.5).",
              f"* MiniFASNet texture on genuine DEV frames: 5th percentile {c['face']['real']['texture']['p5']:.2f}; "
              f"simulated screen median {c['face']['screen']['texture']['p50']:.2f}, simulated print median "
              f"{c['face']['print']['texture']['p50']:.2f}."]
    L += ["", "## Voice anti-spoofing", "",
          "| Source | Attack | Expected digits | Heard | Phrase check | AASIST real-speech prob | Accepted |",
          "|---|---|---|---|---|---|---|"]
    for r in voice:
        L.append(f"| {r['source']} | {r['attack']} | {r['expected']} | {r['heard'] or '(none)'} | "
                 f"{'pass' if r['phrase_ok'] else 'FAIL'} | {r['aasist_real_prob']:.3f} | "
                 f"{'**YES**' if r['passed'] else 'no'} |")
    tts = [r for r in voice if "text-to-speech" in r["attack"]]
    if tts:
        L += ["", "TTS voice similarity to the real speaker (ECAPA cosine): " +
              ", ".join(str(r.get("voice_similarity_to_real_speaker")) for r in tts) +
              f". The deployed voice threshold is {res['voice_threshold']:.3f}; "
              f"{sum(1 for r in tts if (r.get('voice_similarity_to_real_speaker') or -1) >= res['voice_threshold'])}"
              f" of {len(tts)} TTS clips reached it against a single 4 s clip of the speaker (the app compares with a "
              "3-phrase template, and the face and liveness must also pass). A TTS clip that passes the digit and "
              "synthetic-speech checks still has to match the enrolled voice; a voice CLONE of the user was not tested."]
    p = res.get("perf", {})
    if p:
        L += ["", "## Speed (this CPU)", "",
              f"* Face phase (passive checks + embeddings, after the 4 steps): median {p['face_phase_ms_median']} ms.",
              f"* Voice checks (whisper + AASIST + ECAPA, ~4 s audio, sequential here; the server runs them in "
              f"parallel): median {p['voice_ms_median']} ms."]
    L += ["", "## Known gaps", "",
          "* Simulated attacks only exercise the cues they were designed for. Real prints, real screens and real "
          "masks have to be tested physically (instructions below).",
          "* Realistic 3-D masks and real-time deepfake injection (virtual camera) are not tested and not defended "
          "beyond the generic texture model.",
          "* A replay of a recording in which the user said the same digits is defeated only because the digits are "
          "random per attempt (1 in 10^6 phrases, minus the one-error tolerance).", "",
          "## How to run real attack tests", "",
          "1. Enroll yourself in the app (`run_dualkey.bat`, then Enroll).",
          "2. **Printed photo**: print a frontal photo of yourself (A4, colour). Start Log in, hold the print in front "
          "of the camera and try to follow the prompts by tilting it. Record the verdict and reason shown on screen. "
          "Repeat 5 times. Optionally save a photo of the print and run "
          "`python eval/spoof_check.py --image print.jpg --label \"A4 colour laser print\"`.",
          "3. **Phone-screen photo**: show the same photo on a phone at full brightness; repeat step 2.",
          "4. **Phone-screen video replay**: record a video of yourself doing turns and a blink, play it on the phone "
          "in front of the webcam during Log in. Also run `python eval/spoof_check.py --video replay_capture.mp4 "
          "--label \"phone replay\"` on a webcam recording of that replay.",
          "5. **Voice replay**: record yourself saying different digits, play it back during the voice step; then run "
          "`python eval/spoof_check.py --audio replay.wav --expect 729416 --label \"voice replay\"`.",
          "6. Write each outcome (attack, device, verdict, reason, number of tries) into the 'Real attacks' table "
          "below. Never report a simulated row as a real one.", "",
          "### Real attacks (fill in)", "", "| Date | Attack | Device | Tries | Rejected | Reason shown |",
          "|---|---|---|---|---|---|", "| | | | | | |", ""]
    (HERE / "spoof_tests.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--audio-clips", type=int, default=6)
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--audio")
    ap.add_argument("--expect", help="digits that should be heard in --audio")
    ap.add_argument("--label")
    args = ap.parse_args()
    store = TemplateStore(db_path=Path(os.environ["DUALKEY_DATA_DIR"]) / "spoof.sqlite3", key=os.urandom(32))
    eng = Engine(store=store)
    eng.limiter.ip_per_minute = 10 ** 6
    eng.limiter.user_failures = 10 ** 6
    user_mode = any([args.image, args.video, args.audio])
    if user_mode and RESULTS.exists():
        res = json.loads(RESULTS.read_text(encoding="utf-8"))
        rows = user_suite(eng, args)
        res["face"] += [r for r in rows if "phrase_ok" not in r]
        res["voice"] += [r for r in rows if "phrase_ok" in r]
    else:
        rng = np.random.default_rng(7)
        print("face suite ...", flush=True)
        face = video_suite(eng, args.clips, rng)
        print("voice suite ...", flush=True)
        voice = audio_suite(eng, rng, args.audio_clips)
        res = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "face": face, "voice": voice}
        if user_mode:
            rows = user_suite(eng, args)
            res["face"] += [r for r in rows if "phrase_ok" not in r]
            res["voice"] += [r for r in rows if "phrase_ok" in r]
        fp = [r["face_phase_ms"] for r in face if "face_phase_ms" in r]
        res["perf"] = {"face_phase_ms_median": int(np.median(fp)) if fp else None,
                       "voice_ms_median": int(np.median([r["ms"] for r in voice])) if voice else None}
    res["check_keys"] = ["challenge", "blink", "texture", "moire", "glare", "micro_motion", "flat_surface",
                         "same_person", "single_face"]
    res["voice_threshold"] = eng.thresholds.voice
    res["generated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    RESULTS.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    write_report(res)
    print("wrote", HERE / "spoof_tests.md")


if __name__ == "__main__":
    main()
