"""DualKey accuracy evaluation on real VoxCeleb2 embeddings.

Protocol (mirrors the app):
* Identity split from the purple study (results/clean/split.json): thresholds are tuned on the 24 DEV identities and
  reported on the 35 unseen TEST identities. The 59 TRAIN identities are not used.
* Enrollment template per identity = L2-normalised mean of the embeddings of 3 enrollment clips (the app averages
  5-8 face frames and 3 spoken phrases). Every clip's face embedding is already the mean of 3 video frames.
  Probes are all clips from sessions (videos) NOT used for enrollment.
* Decision rule = the app's: face >= T_f AND voice >= T_v AND the claimed identity has the top fused score
  (face + voice) / 2 among all enrolled identities, by at least the margin. Liveness/anti-spoofing are not part of
  this measurement (the data has no attacks): impostors here are ZERO-EFFORT (another real person's clip).
* Tuning on DEV: minimise FRR subject to AND-rule FAR <= 0.1% and a cap on each factor's own FAR.
  Two profiles are tuned: BALANCED (each factor alone FAR <= 1%, deployed by default) and STRICT (each factor
  alone FAR <= 0.1%; select it in the app with env DUALKEY_PROFILE=strict). STRICT protects against same-channel
  impostors (everyone uses the same webcam and microphone, which raises impostor scores compared with VoxCeleb)
  at roughly three times the false-reject rate.
* TEST: FAR/FRR at the frozen thresholds, 95% CIs from an identity-level (cluster) bootstrap, plus exact
  Clopper-Pearson intervals on trial counts (these treat trials as independent and are optimistic).

Conditions: the app-like condition uses 3-second voice embeddings (the app's 6-digit phrase is ~3 s; see
extract_short_voice.py). Degraded conditions use the study's dark-face and noisy-voice embeddings (probe side only;
enrollment stays clean, as it would in the app).

Usage: python eval/evaluate.py  -> eval/report.json, eval/report.md
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
EMB = Path(r"C:\fvf\face_voice_fusion\embeddings")
SPLIT = Path(r"C:\Users\unico\OneDrive\Desktop\face_voice_fusion_purple\results\clean\split.json")
N_ENROLL = 3
FAR_TARGET = 0.001
PROFILES = {"strict": 0.001, "balanced": 0.01}
DEPLOYED_PROFILE = "balanced"
MARGINS = (0.0, 0.02, 0.05)
MARGIN_FRR_BUDGET = 0.005      # use the largest margin that costs at most +0.5 pp dev FRR


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------- data
def load_sets(voice_3s_path: Path):
    clean = np.load(EMB / "clean.npz", allow_pickle=True)
    base = {k: clean[k] for k in ("face", "voice", "identity", "session", "sample_id")}
    sid_index = {s: i for i, s in enumerate(base["sample_id"])}
    sets = {"clean": base}
    for name in ("dark", "snr0", "snr5", "snr10"):
        p = EMB / f"{name}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            sets[name] = {"face": d["face"], "voice": d["voice"], "rows": np.array([sid_index[s] for s in d["sample_id"]])}
    v3 = None
    if voice_3s_path.exists():
        d = np.load(voice_3s_path, allow_pickle=True)
        v3 = {"voice": d["voice"], "ok": d["ok"], "rows": np.array([sid_index[s] for s in d["sample_id"]])}
    return sets, v3


def protocol(identity, session, sample_id, ids, usable):
    """Returns enroll rows per identity and probe rows (+ labels). Enrollment = first N_ENROLL usable clips
    (sorted by sample id); probes = usable clips from other sessions."""
    enroll, probes, labels = [], [], []
    kept = []
    for k, ident in enumerate(ids):
        rows = np.flatnonzero((identity == ident) & usable)
        rows = rows[np.argsort(sample_id[rows])]
        if len(rows) < N_ENROLL + 1:
            continue
        e = rows[:N_ENROLL]
        p = rows[~np.isin(session[rows], session[e])]
        if len(p) == 0:
            continue
        kept.append(ident)
        enroll.append(e)
        probes.append(p)
        labels.append(np.full(len(p), len(kept) - 1))
    return kept, enroll, np.concatenate(probes), np.concatenate(labels)


def score_mats(face_all, voice_all, enroll, probe_rows, probe_face=None, probe_voice=None):
    tf = l2n(np.stack([l2n(face_all[e]).mean(0) for e in enroll]))
    tv = l2n(np.stack([l2n(voice_all[e]).mean(0) for e in enroll]))
    pf = l2n(face_all[probe_rows] if probe_face is None else probe_face)
    pv = l2n(voice_all[probe_rows] if probe_voice is None else probe_voice)
    return pf @ tf.T, pv @ tv.T


# ----------------------------------------------------------------------------- decision + rates
def accept(F, V, tf, tv, margin):
    fused = (F + V) / 2
    srt = np.sort(fused, axis=1)
    top, second = srt[:, -1:], srt[:, -2:-1]
    return (tf <= F) & (tv <= V) & (fused >= top) & ((fused - second) >= margin)


def rates(acc, labels, w_id=None):
    n, m = acc.shape
    gen = np.zeros_like(acc, dtype=bool)
    gen[np.arange(n), labels] = True
    if w_id is None:
        far = acc[~gen].mean()
        frr = 1 - acc[gen].mean()
        return float(far), float(frr), int(acc[~gen].sum()), int((~gen).sum()), int((~acc[gen]).sum()), int(n)
    wp = w_id[labels].astype(float)
    W = np.outer(wp, w_id)
    W[gen] = 0
    far = (acc * W).sum() / max(W.sum(), 1e-12)
    frr = ((~acc[gen]) * wp).sum() / max(wp.sum(), 1e-12)
    return float(far), float(frr)


def clopper_pearson(k, n, level=0.95):
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def bootstrap(acc, labels, n_ids, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    has = np.bincount(labels, minlength=n_ids) > 0
    fars, frrs = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        while True:
            c = rng.multinomial(n_ids, np.full(n_ids, 1 / n_ids))
            if np.count_nonzero(c[has]) >= 2:
                break
        fars[b], frrs[b] = rates(acc, labels, c)
    return [float(np.quantile(fars, .025)), float(np.quantile(fars, .975))], \
           [float(np.quantile(frrs, .025)), float(np.quantile(frrs, .975))]


def eer(F, labels):
    n = len(labels)
    gen = np.zeros_like(F, dtype=bool)
    gen[np.arange(n), labels] = True
    g, i = F[gen], F[~gen]
    ts = np.unique(np.quantile(np.r_[g, i], np.linspace(0, 1, 2001)))
    far = np.array([(i >= t).mean() for t in ts])
    frr = np.array([(g < t).mean() for t in ts])
    k = int(np.argmin(np.abs(far - frr)))
    return float((far[k] + frr[k]) / 2), float(ts[k])


def single_far_threshold(F, labels, target):
    n = len(labels)
    gen = np.zeros_like(F, dtype=bool)
    gen[np.arange(n), labels] = True
    imp = np.sort(F[~gen])[::-1]
    k = int(np.floor(target * len(imp)))
    return float(np.nextafter(imp[k], np.inf))


# ----------------------------------------------------------------------------- tuning
def tune(F, V, labels, single_far_max):
    tf_min = single_far_threshold(F, labels, single_far_max)
    tv_min = single_far_threshold(V, labels, single_far_max)
    tfs = np.round(np.arange(np.floor(tf_min * 200) / 200, 0.95, 0.005), 3)
    tvs = np.round(np.arange(np.floor(tv_min * 200) / 200, 0.95, 0.005), 3)
    tfs, tvs = tfs[tfs >= tf_min], tvs[tvs >= tv_min]
    per_margin = {}
    for m in MARGINS:
        best = None
        for tf in tfs:
            for tv in tvs:
                far, frr, *_ = rates(accept(F, V, tf, tv, m), labels)
                if far > FAR_TARGET:
                    continue
                key = (frr, -(tf + tv))
                if best is None or key < best[0]:
                    best = (key, tf, tv, far, frr)
                # FRR only grows with tv beyond this point for fixed tf
                if best is not None and frr > best[0][0] + 0.05:
                    break
        per_margin[m] = {"face_threshold": float(best[1]), "voice_threshold": float(best[2]),
                         "dev_far": best[3], "dev_frr": best[4]}
    base = per_margin[0.0]["dev_frr"]
    chosen = max(m for m in MARGINS if per_margin[m]["dev_frr"] <= base + MARGIN_FRR_BUDGET)
    return chosen, per_margin, {"face_far1pct_threshold": tf_min, "voice_far1pct_threshold": tv_min}


# ----------------------------------------------------------------------------- main
def evaluate(n_boot: int = 1000):
    t0 = time.time()
    split = json.loads(SPLIT.read_text())
    sets, v3 = load_sets(HERE / "cache" / "voice_3s.npz")
    c = sets["clean"]
    ident, sess, sids = c["identity"], c["session"], c["sample_id"]
    n_all = len(ident)
    voice3 = np.zeros_like(c["voice"])
    usable3 = np.zeros(n_all, bool)
    if v3 is not None:
        voice3[v3["rows"]] = v3["voice"]
        usable3[v3["rows"]] = v3["ok"]
    app_like = v3 is not None
    voice_app = voice3 if app_like else c["voice"]
    usable = usable3 if app_like else np.ones(n_all, bool)

    # Face model: ArcFace replaces FaceNet only if eval/arcface_compare.py measured it better (its decision file).
    face_model, face_desc = "facenet", "FaceNet InceptionResnetV1 (VGGFace2), MTCNN-aligned, mean of 3 frames per clip"
    cmp_path, arc_path = HERE / "cache" / "arcface_compare.json", HERE / "cache" / "arcface_faces.npz"
    if cmp_path.exists() and arc_path.exists() and json.loads(cmp_path.read_text(encoding="utf-8")).get("decision") == "switch to ArcFace":
        a = np.load(arc_path)
        arc = np.zeros_like(c["face"])
        arc[a["rows"]] = a["face"]
        found = np.zeros(n_all, bool)
        found[a["rows"]] = a["found"]
        c = dict(c, face=arc)
        usable = usable & found
        face_model = "arcface"
        face_desc = ("ArcFace InsightFace w600k_r50 (ONNX, non-commercial licence), MTCNN 5-point alignment to "
                     "112x112, mean of the same 3 frames per clip")

    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "data": {
        "source": "VoxCeleb2 test subset (C:\\fvf), embeddings from the purple study + 3 s voice re-extraction",
        "face_model": face_desc,
        "voice_model": "ECAPA-TDNN (SpeechBrain, VoxCeleb)",
        "voice_length_app_like": "3.0 s window starting at 0.5 s" if app_like else "up to 10 s (3 s cache missing)",
        "split": {k: len(v) for k, v in split.items()}, "n_enroll_clips": N_ENROLL},
        "rule": "face>=T_f AND voice>=T_v AND claimed is top fused score by >= margin",
        "tuning": {"far_target": FAR_TARGET, "profiles_single_factor_far_max": PROFILES,
                   "deployed_profile": DEPLOYED_PROFILE}}

    # ---------------- DEV tuning (app-like condition)
    dev_ids, dev_enroll, dev_rows, dev_lab = protocol(ident, sess, sids, split["dev"], usable)
    Fd, Vd = score_mats(c["face"], voice_app, dev_enroll, dev_rows)
    profiles = {}
    for pname, cap in PROFILES.items():
        margin, per_margin, singles = tune(Fd, Vd, dev_lab, cap)
        tf, tv = per_margin[margin]["face_threshold"], per_margin[margin]["voice_threshold"]
        far, frr, kfa, nimp, kfr, ngen = rates(accept(Fd, Vd, tf, tv, margin), dev_lab)
        profiles[pname] = {"single_factor_far_max": cap, "face_threshold": tf, "voice_threshold": tv,
                           "margin": margin, "per_margin": {str(k): v for k, v in per_margin.items()},
                           "single_factor_thresholds": singles, "dev_far": far, "dev_frr": frr,
                           "dev_false_accepts": kfa, "dev_false_rejects": kfr}
    dp = profiles[DEPLOYED_PROFILE]
    tf, tv, margin = dp["face_threshold"], dp["voice_threshold"], dp["margin"]
    report["dev"] = {"identities": len(dev_ids), "genuine_trials": ngen, "impostor_trials": nimp,
                     "profiles": profiles, "far": dp["dev_far"], "frr": dp["dev_frr"],
                     "false_accepts": dp["dev_false_accepts"], "false_rejects": dp["dev_false_rejects"],
                     "face_eer": eer(Fd, dev_lab)[0], "voice_eer": eer(Vd, dev_lab)[0]}

    # ---------------- TEST at frozen thresholds
    test_ids, te_enroll, te_rows, te_lab = protocol(ident, sess, sids, split["test"], usable)
    conds = {}

    def run(name, desc, probe_face=None, probe_voice=None, voice_all=voice_app, thr=None):
        F, V = score_mats(c["face"], voice_all, te_enroll, te_rows, probe_face, probe_voice)
        tf, tv, margin = thr or (dp["face_threshold"], dp["voice_threshold"], dp["margin"])
        acc = accept(F, V, tf, tv, margin)
        far_, frr_, kfa_, nimp_, kfr_, ngen_ = rates(acc, te_lab)
        far_ci, frr_ci = bootstrap(acc, te_lab, len(test_ids), n_boot)
        gen = np.zeros_like(F, dtype=bool)
        gen[np.arange(len(te_lab)), te_lab] = True
        conds[name] = {
            "description": desc, "genuine_trials": ngen_, "impostor_trials": nimp_,
            "far": far_, "frr": frr_, "false_accepts": kfa_, "false_rejects": kfr_,
            "far_ci95_bootstrap": far_ci, "frr_ci95_bootstrap": frr_ci,
            "far_ci95_exact": list(clopper_pearson(kfa_, nimp_)), "frr_ci95_exact": list(clopper_pearson(kfr_, ngen_)),
            "face_only": {"far": float((F[~gen] >= tf).mean()), "frr": float((F[gen] < tf).mean()),
                          "eer": eer(F, te_lab)[0]},
            "voice_only": {"far": float((V[~gen] >= tv).mean()), "frr": float((V[gen] < tv).mean()),
                           "eer": eer(V, te_lab)[0]},
        }

    run("app_like", "Clean face + 3 s clean voice (closest to the app)")
    for pname, p in profiles.items():
        if pname != DEPLOYED_PROFILE:
            run(f"app_like_{pname}", f"Same as app_like, {pname.upper()} profile thresholds (not deployed)",
                thr=(p["face_threshold"], p["voice_threshold"], p["margin"]))
    if app_like:
        run("clean_10s_voice", "Clean face + up to 10 s clean voice (study setting)", voice_all=c["voice"])
    for name, desc in (("dark", "Dark face (brightness x0.3 + sensor noise)"),
                       ("snr10", "Voice with white noise at 10 dB SNR (10 s clips)"),
                       ("snr5", "Voice with white noise at 5 dB SNR (10 s clips)"),
                       ("snr0", "Voice with white noise at 0 dB SNR (10 s clips)")):
        if name not in sets:
            continue
        d = sets[name]
        lookup = {r: i for i, r in enumerate(d["rows"])}
        idx = np.array([lookup[r] for r in te_rows])
        if name == "dark":
            if face_model == "arcface":
                dp_ = HERE / "cache" / "arcface_faces_dark.npz"
                if not dp_.exists():
                    continue
                dd = np.load(dp_)
                lk = {r: i for i, r in enumerate(dd["rows"])}
                run(name, desc + " + 3 s clean voice", probe_face=dd["face"][[lk[r] for r in te_rows]])
            else:
                run(name, desc + " + 3 s clean voice", probe_face=d["face"][idx])
        else:   # noisy probes are 10 s clips, so compare against 10 s clean templates for consistency
            run(name, desc, probe_voice=d["voice"][idx], voice_all=c["voice"])
    for extra in ("snr10_3s", "snr5_3s", "snr0_3s"):
        p = HERE / "cache" / f"voice_3s_{extra.split('_')[0]}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            lookup = {s: i for i, s in enumerate(d["sample_id"])}
            idx = np.array([lookup[s] for s in sids[te_rows]])
            run(extra, f"3 s voice with white noise at {extra[3:].split('_')[0]} dB SNR + clean face",
                probe_voice=d["voice"][idx])

    report["test"] = {"identities": len(test_ids), "conditions": conds}
    report["deployed"] = {"face_threshold": tf, "voice_threshold": tv, "margin": margin, "far_target": FAR_TARGET,
                          "face_model": face_model, "tuned_on": "dev", "condition": "app_like",
                          "profile": DEPLOYED_PROFILE}
    a = conds["app_like"]
    report["summary"] = {"test_far": a["far"], "test_frr": a["frr"], "test_far_ci95": a["far_ci95_bootstrap"],
                         "test_frr_ci95": a["frr_ci95_bootstrap"], "n_test_identities": len(test_ids),
                         "n_genuine": a["genuine_trials"], "n_impostor": a["impostor_trials"],
                         "condition": "app_like"}

    def _summ(c_):
        return {"test_far": c_["far"], "test_frr": c_["frr"], "test_far_ci95": c_["far_ci95_bootstrap"],
                "test_frr_ci95": c_["frr_ci95_bootstrap"], "n_test_identities": len(test_ids),
                "n_genuine": c_["genuine_trials"], "n_impostor": c_["impostor_trials"], "condition": "app_like"}
    report["summary_by_profile"] = {p: _summ(conds["app_like" if p == DEPLOYED_PROFILE else f"app_like_{p}"])
                                    for p in profiles}
    report["limits"] = [
        "VoxCeleb2 is celebrity interview video, not laptop-webcam/microphone data; real webcam FRR may differ.",
        "The face models were trained on large celebrity datasets (FaceNet: VGGFace2; ArcFace w600k_r50: WebFace600K) "
        "and ECAPA on VoxCeleb; these may contain the test identities, so the numbers can be optimistic.",
        "Dark condition: clips where no face was detected after darkening are scored as rejections (counted in FRR).",
        "Only zero-effort impostors (other real people) are tested. Presentation attacks are covered separately by "
        "eval/spoof_check.py (simulated) and need real printed-photo / phone-replay tests.",
        "The voice is free interview speech, not the app's spoken digits; the 3 s window only matches the length.",
        "The best-match rule is evaluated with all test identities enrolled (gallery of 35); the app gallery is smaller.",
        "Bootstrap CIs resample identities with the gallery fixed; exact CIs treat trials as independent (optimistic).",
        "A FAR of 0 false accepts means 'below about 3/N', not zero; see the exact upper bound.",
        "Anti-spoofing is not part of these numbers. The AASIST synthetic-voice screen runs at a cut-off that lets 95% "
        "of genuine DEV speech pass and caught only about half of Windows TTS clips in eval/calibrate_pad.py, so it is "
        "advisory strength; the random digits and the ECAPA voice match are the main voice defences.",
    ]
    report["runtime_s"] = round(time.time() - t0, 1)
    return report


def pct(x, d=2):
    return f"{100 * x:.{d}f}%"


def write_md(rep, path):
    d, dep, te = rep["dev"], rep["deployed"], rep["test"]
    L = ["# DualKey evaluation report", "",
         f"Generated {rep['generated']} by `eval/evaluate.py`. Every number below was measured by that script.", "",
         "## Setup", "",
         f"* Data: {rep['data']['source']}.",
         f"* Face: {rep['data']['face_model']}. Voice: {rep['data']['voice_model']}; app-like voice length: "
         f"{rep['data']['voice_length_app_like']}.",
         f"* Identity split: {rep['data']['split']} (train identities unused). Thresholds tuned on DEV only.",
         f"* Enrollment template = mean of {rep['data']['n_enroll_clips']} clips; probes = clips from other videos.",
         f"* Rule: {rep['rule']}.",
         f"* Tuning target: AND-rule FAR <= {pct(rep['tuning']['far_target'], 1)} on DEV, plus a cap on each "
         "factor's own DEV FAR: BALANCED <= 1% (deployed by default) or STRICT <= 0.1% (env DUALKEY_PROFILE=strict). "
         "STRICT guards against same-channel impostors (one shared webcam and microphone) at about 3x the FRR.", "",
         f"## Thresholds tuned on DEV ({d['identities']} identities, {d['genuine_trials']} genuine / "
         f"{d['impostor_trials']} impostor trials)", "",
         "| Profile | Face T_f | Voice T_v | Margin | DEV FAR (false accepts) | DEV FRR (false rejects) |",
         "|---|---|---|---|---|---|"]
    for pname, p in d["profiles"].items():
        tag = " (deployed)" if pname == dep["profile"] else ""
        L.append(f"| {pname}{tag} | {p['face_threshold']:.3f} | {p['voice_threshold']:.3f} | {p['margin']:.2f} | "
                 f"{pct(p['dev_far'], 3)} ({p['dev_false_accepts']}) | {pct(p['dev_frr'])} "
                 f"({p['dev_false_rejects']}) |")
    L += ["", "Margin options on DEV (deployed profile): " + "; ".join(
        f"m={k}: T_f={v['face_threshold']:.3f}, T_v={v['voice_threshold']:.3f}, FRR {pct(v['dev_frr'])}"
        for k, v in d["profiles"][dep["profile"]]["per_margin"].items()) + ".", "",
          f"## TEST results ({te['identities']} unseen identities, thresholds frozen)", "",
         "| Condition | Genuine / impostor trials | FAR (false accepts) | FAR 95% CI bootstrap | FAR 95% CI exact | "
         "FRR (false rejects) | FRR 95% CI bootstrap | Face-only FAR / FRR | Voice-only FAR / FRR |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, c in te["conditions"].items():
        L.append(f"| **{name}**: {c['description']} | {c['genuine_trials']} / {c['impostor_trials']} | "
                 f"{pct(c['far'], 3)} ({c['false_accepts']}) | {pct(c['far_ci95_bootstrap'][0], 3)} – "
                 f"{pct(c['far_ci95_bootstrap'][1], 3)} | {pct(c['far_ci95_exact'][0], 3)} – "
                 f"{pct(c['far_ci95_exact'][1], 3)} | {pct(c['frr'])} ({c['false_rejects']}) | "
                 f"{pct(c['frr_ci95_bootstrap'][0])} – {pct(c['frr_ci95_bootstrap'][1])} | "
                 f"{pct(c['face_only']['far'])} / {pct(c['face_only']['frr'])} | "
                 f"{pct(c['voice_only']['far'])} / {pct(c['voice_only']['frr'])} |")
    L += ["", "Single-factor EERs on TEST (reference): " + "; ".join(
        f"{n}: face {pct(c['face_only']['eer'])}, voice {pct(c['voice_only']['eer'])}"
        for n, c in te["conditions"].items()) + ".", "", "## Limits", ""]
    L += [f"* {x}" for x in rep["limits"]]
    if "arcface" in rep:
        L += ["", "## ArcFace comparison", "", rep["arcface"].get("note", "")]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    rep = evaluate(args.boot)
    arc = HERE / "cache" / "arcface_compare.json"
    if arc.exists():
        rep["arcface"] = json.loads(arc.read_text())
    (HERE / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    write_md(rep, HERE / "report.md")
    s = rep["summary"]
    print(f"deployed T_f={rep['deployed']['face_threshold']} T_v={rep['deployed']['voice_threshold']} "
          f"margin={rep['deployed']['margin']}")
    print(f"TEST app_like FAR {pct(s['test_far'], 3)} CI {s['test_far_ci95']}  FRR {pct(s['test_frr'])} "
          f"CI {s['test_frr_ci95']}  ({rep['runtime_s']} s)")


if __name__ == "__main__":
    main()
