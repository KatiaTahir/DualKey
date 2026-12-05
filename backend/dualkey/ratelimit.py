"""Rate limiting.

* Per IP: sliding window of POST /api requests (default 30 per 60 s).
* Per user: failed logins in a sliding 10-minute window. Reaching the limit (5) locks the user out for
  LOCKOUT_BASE_S * 2**(n-1) seconds where n counts lockouts in the last 24 h (capped at LOCKOUT_MAX_S).
  A successful login clears the failure window (not the lockout history).
Everything is in memory; usernames are kept only as keys, never logged.
"""
from __future__ import annotations

import math
import threading
import time
from collections import defaultdict, deque

from . import config


class RateLimiter:
    def __init__(self, ip_per_minute=config.IP_PER_MINUTE, user_failures=config.USER_FAILURES,
                 user_window_s=config.USER_WINDOW_S, lockout_base_s=config.LOCKOUT_BASE_S,
                 lockout_max_s=config.LOCKOUT_MAX_S, clock=time.monotonic):
        self.ip_per_minute = ip_per_minute
        self.user_failures = user_failures
        self.user_window_s = user_window_s
        self.lockout_base_s = lockout_base_s
        self.lockout_max_s = lockout_max_s
        self.clock = clock
        self._lock = threading.Lock()
        self._ip: dict[str, deque] = defaultdict(deque)
        self._fail: dict[str, deque] = defaultdict(deque)
        self._locked_until: dict[str, float] = {}
        self._lockouts: dict[str, deque] = defaultdict(deque)

    def hit_ip(self, ip: str) -> float:
        """Record one request. Returns 0 if allowed, else seconds to wait."""
        now = self.clock()
        with self._lock:
            q = self._ip[ip]
            while q and q[0] <= now - 60:
                q.popleft()
            if len(q) >= self.ip_per_minute:
                return max(1.0, math.ceil(q[0] + 60 - now))
            q.append(now)
            return 0.0

    def user_retry_after(self, user: str) -> float:
        now = self.clock()
        with self._lock:
            until = self._locked_until.get(user, 0.0)
            return float(math.ceil(until - now)) if until > now else 0.0

    def record_failure(self, user: str) -> float:
        """Returns the lockout length in seconds if this failure triggered one, else 0."""
        now = self.clock()
        with self._lock:
            q = self._fail[user]
            while q and q[0] <= now - self.user_window_s:
                q.popleft()
            q.append(now)
            if len(q) < self.user_failures:
                return 0.0
            hist = self._lockouts[user]
            while hist and hist[0] <= now - 86400:
                hist.popleft()
            hist.append(now)
            length = min(self.lockout_max_s, self.lockout_base_s * 2 ** (len(hist) - 1))
            self._locked_until[user] = now + length
            q.clear()
            return float(length)

    def record_success(self, user: str) -> None:
        with self._lock:
            self._fail.pop(user, None)
