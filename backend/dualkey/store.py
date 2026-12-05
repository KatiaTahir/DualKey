"""Encrypted template store.

* Only embeddings are stored, never images or audio.
* Every template blob is AES-256-GCM encrypted (random 96-bit nonce per write, username bound as associated data,
  so a blob copied onto another user's row fails to decrypt).
* The key comes from env DUALKEY_KEY (64 hex chars or urlsafe-base64 of 32 bytes) or is generated on first run into
  %APPDATA%\\DualKey\\key. It is never written inside the project folder.
* SQLite holds metadata (username, created time, counts) and the ciphertext.
* There is no attempt log: only anonymous counters.
"""
from __future__ import annotations

import base64
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .config import ROOT, data_dir

KEY_ENV = "DUALKEY_KEY"


class KeyError_(RuntimeError):
    pass


def _parse_key(text: str) -> bytes:
    text = text.strip()
    try:
        raw = bytes.fromhex(text)
    except ValueError:
        raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    if len(raw) != 32:
        raise KeyError_("DUALKEY_KEY must decode to 32 bytes (AES-256)")
    return raw


def _inside_project(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def load_or_create_key(folder: Path | None = None) -> bytes:
    env = os.environ.get(KEY_ENV)
    if env:
        return _parse_key(env)
    folder = Path(folder or data_dir())
    if _inside_project(folder):
        raise KeyError_("Refusing to keep the encryption key inside the project folder")
    path = folder / "key"
    if path.exists():
        return _parse_key(path.read_text(encoding="ascii"))
    folder.mkdir(parents=True, exist_ok=True)
    key = AESGCM.generate_key(bit_length=256)
    # create exclusively so two processes never write different keys
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(key.hex())
    return key


def normalize_username(name: str) -> str:
    return name.strip().lower()


class TemplateStore:
    def __init__(self, db_path: Path | None = None, key: bytes | None = None):
        folder = data_dir()
        self.db_path = Path(db_path or folder / "dualkey.sqlite3")
        if _inside_project(self.db_path):
            raise KeyError_("Refusing to keep the template database inside the project folder")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._aes = AESGCM(key if key is not None else load_or_create_key())
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.execute("""CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY, created REAL NOT NULL, face_frames INTEGER NOT NULL,
            voice_phrases INTEGER NOT NULL, blob BLOB NOT NULL)""")
        self._db.execute("CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL)")
        self._db.commit()
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    # ------------------------------------------------------------ crypto
    def _encrypt(self, username: str, face: np.ndarray, voice: np.ndarray) -> bytes:
        payload = np.concatenate([np.asarray(face, np.float32), np.asarray(voice, np.float32)]).tobytes()
        nonce = secrets.token_bytes(12)
        header = np.array([len(face), len(voice)], dtype="<u2").tobytes()
        return b"DK1" + header + nonce + self._aes.encrypt(nonce, payload, username.encode())

    def _decrypt(self, username: str, blob: bytes) -> tuple[np.ndarray, np.ndarray]:
        if blob[:3] != b"DK1":
            raise ValueError("unknown template format")
        nf, nv = np.frombuffer(blob[3:7], dtype="<u2")
        nonce, ct = blob[7:19], blob[19:]
        vec = np.frombuffer(self._aes.decrypt(nonce, ct, username.encode()), dtype=np.float32)
        return vec[:nf].copy(), vec[nf:nf + nv].copy()

    # ------------------------------------------------------------ users
    def exists(self, username: str) -> bool:
        with self._lock:
            row = self._db.execute("SELECT 1 FROM users WHERE username=?", (normalize_username(username),)).fetchone()
        return row is not None

    def add(self, username: str, face: np.ndarray, voice: np.ndarray, face_frames: int, voice_phrases: int) -> None:
        u = normalize_username(username)
        blob = self._encrypt(u, face, voice)
        with self._lock:
            self._db.execute("INSERT INTO users VALUES (?,?,?,?,?)", (u, time.time(), face_frames, voice_phrases, blob))
            self._db.commit()
            self._cache = None

    def replace(self, username: str, face: np.ndarray, voice: np.ndarray, face_frames: int, voice_phrases: int) -> None:
        """Overwrite an existing user's template (re-enrollment after proving it is the same person)."""
        u = normalize_username(username)
        blob = self._encrypt(u, face, voice)
        with self._lock:
            cur = self._db.execute("UPDATE users SET created=?, face_frames=?, voice_phrases=?, blob=? WHERE username=?",
                                   (time.time(), face_frames, voice_phrases, blob, u))
            self._db.commit()
            self._cache = None
        if cur.rowcount != 1:
            raise KeyError(u)

    def delete(self, username: str) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM users WHERE username=?", (normalize_username(username),))
            self._db.commit()
            self._cache = None
        return cur.rowcount > 0

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def all_templates(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Decrypted templates, kept only in this process's memory."""
        with self._lock:
            if self._cache is None:
                rows = self._db.execute("SELECT username, blob FROM users").fetchall()
                self._cache = {u: self._decrypt(u, b) for u, b in rows}
            return dict(self._cache)

    # ------------------------------------------------------------ anonymous counters
    def bump(self, name: str) -> None:
        with self._lock:
            self._db.execute("INSERT INTO counters VALUES (?,1) ON CONFLICT(name) DO UPDATE SET value=value+1", (name,))
            self._db.commit()

    def reset_counters(self) -> None:
        """Zero the anonymous scoreboard counters (e.g. at the start of an event). Users are not touched."""
        with self._lock:
            self._db.execute("DELETE FROM counters")
            self._db.commit()

    def counters(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT name, value FROM counters").fetchall()
        out = dict.fromkeys(("attempts", "granted", "denied", "spoof_detected", "enrollments"), 0)
        out.update({k: int(v) for k, v in rows})
        return out

    def close(self) -> None:
        with self._lock:
            self._db.close()
