import numpy as np
import pytest

from dualkey import store as st
from dualkey.config import ROOT


def _vecs(seed=0):
    r = np.random.default_rng(seed)
    f, v = r.standard_normal(512).astype(np.float32), r.standard_normal(192).astype(np.float32)
    return f / np.linalg.norm(f), v / np.linalg.norm(v)


def test_key_created_outside_project(tmp_path):
    key = st.load_or_create_key(tmp_path)
    assert len(key) == 32
    assert (tmp_path / "key").exists()
    assert st.load_or_create_key(tmp_path) == key            # stable across runs


def test_key_refused_inside_project():
    with pytest.raises(st.KeyError_):
        st.load_or_create_key(ROOT / "backend")


def test_db_refused_inside_project():
    with pytest.raises(st.KeyError_):
        st.TemplateStore(db_path=ROOT / "x.sqlite3", key=b"\0" * 32)


def test_env_key(monkeypatch, tmp_path):
    monkeypatch.setenv("DUALKEY_KEY", "11" * 32)
    assert st.load_or_create_key(tmp_path) == bytes.fromhex("11" * 32)
    assert not (tmp_path / "key").exists()


def test_roundtrip_and_ciphertext(tmp_path):
    s = st.TemplateStore(db_path=tmp_path / "db.sqlite3", key=b"k" * 32)
    f, v = _vecs()
    s.add("Alice", f, v, 7, 3)
    assert s.exists("alice") and s.count() == 1
    tf, tv = s.all_templates()["alice"]
    assert np.allclose(tf, f) and np.allclose(tv, v)
    s.close()
    raw = (tmp_path / "db.sqlite3").read_bytes()
    assert f.tobytes()[:64] not in raw and v.tobytes()[:64] not in raw   # embeddings are not stored in clear


def test_wrong_key_or_swapped_blob_fails(tmp_path):
    s = st.TemplateStore(db_path=tmp_path / "db.sqlite3", key=b"k" * 32)
    f, v = _vecs()
    s.add("alice", f, v, 7, 3)
    s.add("bob", *_vecs(1), 7, 3)
    s._db.execute("UPDATE users SET blob=(SELECT blob FROM users WHERE username='alice') WHERE username='bob'")
    s._db.commit()
    s._cache = None
    with pytest.raises(Exception):
        s.all_templates()            # the username is bound as associated data
    s.close()
    s2 = st.TemplateStore(db_path=tmp_path / "db2.sqlite3", key=b"k" * 32)
    s2.add("carol", f, v, 1, 3)
    s2.close()
    s3 = st.TemplateStore(db_path=tmp_path / "db2.sqlite3", key=b"x" * 32)
    with pytest.raises(Exception):
        s3.all_templates()
    s3.close()


def test_reset_counters_keeps_users(tmp_path):
    s = st.TemplateStore(db_path=tmp_path / "t.sqlite3", key=b"k" * 32)
    s.add("alice", np.ones(512, np.float32), np.ones(192, np.float32), 3, 3)
    s.bump("attempts"); s.bump("granted")
    s.reset_counters()
    assert s.counters()["attempts"] == 0 and s.counters()["granted"] == 0
    assert s.exists("alice")


def test_counters_are_anonymous(tmp_path):
    s = st.TemplateStore(db_path=tmp_path / "db.sqlite3", key=b"k" * 32)
    s.bump("granted")
    s.bump("granted")
    assert s.counters()["granted"] == 2
    tables = {r[0] for r in s._db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"users", "counters"}
    s.close()
