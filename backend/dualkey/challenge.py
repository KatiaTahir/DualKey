"""HMAC-signed, single-use, short-lived challenges and the per-attempt server state.

The token carries the challenge (actions, phrases, expiry) and is signed with a random per-process key, so the
browser cannot change the actions or phrases. The server additionally keeps the attempt state keyed by the
challenge id; a finished attempt id is burned and can never be used again.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import dataclass, field

from . import config

_rng = secrets.SystemRandom()


class ChallengeError(Exception):
    def __init__(self, code: str, message: str, status: int = 401):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def random_actions(rng=_rng) -> list[str]:
    """4 of the 6 actions in random order; close_eyes is always directly followed by open_eyes."""
    poses = list(config.POSE_ACTIONS)
    rng.shuffle(poses)
    if rng.random() < config.BLINK_PAIR_PROB:
        units = [[poses[0]], [poses[1]], ["close_eyes", "open_eyes"]]
        rng.shuffle(units)
        return [a for u in units for a in u]
    return poses


def random_phrase(rng=_rng, n=config.PHRASE_DIGITS) -> str:
    # avoid immediate repeats ("7 7") which whisper tends to merge
    out = []
    while len(out) < n:
        d = str(rng.randrange(10))
        if not out or out[-1] != d:
            out.append(d)
    return " ".join(out)


@dataclass
class Attempt:
    cid: str
    mode: str
    username: str
    actions: list[str]
    phrases: list[str]
    deadline: float
    stage: str = "baseline"                   # baseline -> steps -> face -> voice -> done
    step_index: int = 0
    baseline_tries: int = 0
    step_tries: int = 0
    phrase_tries: dict = field(default_factory=dict)
    baseline: dict | None = None              # measurements of the baseline frames
    steps: list = field(default_factory=list)  # per-step measurement dicts
    frames: list = field(default_factory=list)  # (tag, rgb ndarray, observation) kept in memory only
    face_probe: object = None                 # averaged probe face embedding
    face_template: object = None              # enroll: averaged template embedding
    liveness: dict | None = None
    voice_embs: list = field(default_factory=list)
    replacing: bool = False                   # enroll over an existing username (must prove it is the same person)
    started: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def wipe(self) -> None:
        """Drop all media and embeddings held for this attempt."""
        self.frames.clear()
        self.voice_embs.clear()
        self.face_probe = self.face_template = None
        self.__dict__.pop("_base_emb", None)


class ChallengeBook:
    def __init__(self, ttl_s: float = config.CHALLENGE_TTL_S, clock=time.time):
        self._key = secrets.token_bytes(32)
        self.ttl_s = ttl_s
        self.clock = clock
        self._lock = threading.Lock()
        self._active: dict[str, Attempt] = {}
        self._burned: dict[str, float] = {}

    def _sign(self, body: bytes) -> str:
        return base64.urlsafe_b64encode(hmac.new(self._key, body, hashlib.sha256).digest()).decode().rstrip("=")

    def issue(self, mode: str, username: str) -> tuple[str, Attempt]:
        now = self.clock()
        cid = secrets.token_hex(16)
        n_phrases = config.ENROLL_PHRASES if mode == "enroll" else 1
        att = Attempt(cid=cid, mode=mode, username=username, actions=random_actions(),
                      phrases=[random_phrase() for _ in range(n_phrases)], deadline=now + self.ttl_s)
        payload = {"cid": cid, "mode": mode, "user": username, "actions": att.actions, "phrases": att.phrases,
                   "iat": now, "exp": att.deadline}
        body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).rstrip(b"=")
        token = body.decode() + "." + self._sign(body)
        with self._lock:
            self._gc(now)
            self._active[cid] = att
        return token, att

    def resolve(self, token: str | None) -> Attempt:
        if not token or token.count(".") != 1:
            raise ChallengeError("invalid_challenge", "Missing or malformed challenge token")
        body, sig = token.split(".")
        if not hmac.compare_digest(sig, self._sign(body.encode())):
            raise ChallengeError("invalid_challenge", "Challenge signature is not valid")
        try:
            payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            cid = payload["cid"]
        except (ValueError, KeyError, TypeError):
            raise ChallengeError("invalid_challenge", "Challenge token could not be read")
        now = self.clock()
        with self._lock:
            if cid in self._burned:
                raise ChallengeError("challenge_used", "This challenge was already used. Start a new attempt.", 409)
            att = self._active.get(cid)
        if att is None:
            raise ChallengeError("invalid_challenge", "Unknown challenge (the server may have restarted)")
        if (att.actions != payload.get("actions") or att.phrases != payload.get("phrases")
                or att.mode != payload.get("mode") or att.username != payload.get("user")):
            raise ChallengeError("invalid_challenge", "Challenge does not match the server's record")
        if now > att.deadline:
            self.burn(att)
            raise ChallengeError("challenge_expired", "The challenge expired. Start a new attempt.")
        with self._lock:
            self._gc(now)   # free the frames of abandoned attempts promptly, not only when a new attempt starts
        return att

    def extend(self, att: Attempt) -> float:
        att.deadline = self.clock() + self.ttl_s
        return att.deadline

    def burn(self, att: Attempt) -> None:
        att.stage = "done"
        att.wipe()
        with self._lock:
            self._active.pop(att.cid, None)
            self._burned[att.cid] = self.clock()

    def _gc(self, now: float) -> None:
        for cid in [c for c, a in self._active.items() if now > a.deadline + 5]:
            self._active.pop(cid).wipe()
            self._burned[cid] = now
        for cid in [c for c, t in self._burned.items() if now - t > 3600]:
            self._burned.pop(cid)
