import numpy as np

from dualkey.config import Thresholds
from dualkey.decide import accept_matrix, decide_login

T = Thresholds(face=0.5, voice=0.4, margin=0.05)


def unit(seed, d):
    v = np.random.default_rng(seed).standard_normal(d).astype(np.float32)
    return v / np.linalg.norm(v)


def mix(a, b, w):
    v = w * a + (1 - w) * b
    return v / np.linalg.norm(v)


A_F, A_V, B_F, B_V = unit(1, 512), unit(2, 192), unit(3, 512), unit(4, 192)
TEMPL = {"alice": (A_F, A_V), "bob": (B_F, B_V)}


def test_grant_genuine():
    d = decide_login("alice", A_F, A_V, TEMPL, T)
    assert d["granted"] and d["verdict"] == "ACCESS GRANTED" and d["reason_code"] == "ok"
    assert d["face"]["percent"] == 100 and d["best_match"]["passed"]


def test_one_factor_never_enough():
    assert decide_login("alice", A_F, B_V, TEMPL, T)["reason_code"] == "voice_mismatch"
    assert decide_login("alice", B_F, A_V, TEMPL, T)["reason_code"] == "face_mismatch"
    assert not decide_login("alice", B_F, B_V, TEMPL, T)["granted"]


def test_unknown_user_is_generic():
    d = decide_login("zed", A_F, A_V, TEMPL, T)
    assert not d["granted"] and d["reason_code"] == "no_match" and d["face"]["score"] is None


def test_spoof_and_phrase_gates_first():
    assert decide_login("alice", A_F, A_V, TEMPL, T, synth_ok=False)["verdict"] == "SPOOF DETECTED"
    assert decide_login("alice", A_F, A_V, TEMPL, T, phrase_ok=False)["reason_code"] == "phrase_mismatch"


def test_not_best_match():
    # near-twin of alice: a probe between them passes both thresholds, but the margin is too small
    twin_f, twin_v = mix(A_F, unit(9, 512), 0.97), mix(A_V, unit(10, 192), 0.97)
    t = {"alice": (A_F, A_V), "twin": (twin_f, twin_v)}
    pf, pv = mix(A_F, twin_f, 0.5), mix(A_V, twin_v, 0.5)
    d = decide_login("alice", pf, pv, t, T)
    assert d["face"]["passed"] and d["voice"]["passed"] and not d["best_match"]["passed"]
    assert d["reason_code"] == "not_best_match" and not d["granted"]


def test_accept_matrix_matches_rule():
    F = np.array([[0.9, 0.2], [0.6, 0.58]])
    V = np.array([[0.8, 0.1], [0.5, 0.5]])
    acc = accept_matrix(F, V, 0.5, 0.4, 0.05)
    assert acc[0, 0] and not acc[0, 1]
    assert not acc[1, 0] and not acc[1, 1]      # margin 0.01 < 0.05
