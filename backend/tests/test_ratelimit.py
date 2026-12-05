from dualkey.ratelimit import RateLimiter


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


def test_ip_limit():
    c = Clock()
    rl = RateLimiter(ip_per_minute=30, clock=c)
    assert all(rl.hit_ip("1.2.3.4") == 0 for _ in range(30))
    assert rl.hit_ip("1.2.3.4") >= 1
    assert rl.hit_ip("5.6.7.8") == 0
    c.t += 61
    assert rl.hit_ip("1.2.3.4") == 0


def test_user_lockout_and_backoff():
    c = Clock()
    rl = RateLimiter(user_failures=5, user_window_s=600, lockout_base_s=60, clock=c)
    for _ in range(4):
        assert rl.record_failure("alice") == 0
    assert rl.record_failure("alice") == 60
    assert 59 <= rl.user_retry_after("alice") <= 60
    assert rl.user_retry_after("bob") == 0
    c.t += 61
    assert rl.user_retry_after("alice") == 0
    for _ in range(4):
        rl.record_failure("alice")
    assert rl.record_failure("alice") == 120        # backoff doubles


def test_failures_expire_and_success_clears():
    c = Clock()
    rl = RateLimiter(user_failures=5, user_window_s=600, clock=c)
    for _ in range(4):
        rl.record_failure("u")
    c.t += 601
    assert rl.record_failure("u") == 0               # old failures left the window
    for _ in range(3):
        rl.record_failure("u")
    rl.record_success("u")
    assert rl.record_failure("u") == 0
