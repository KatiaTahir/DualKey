import pytest

from dualkey import config
from dualkey.challenge import ChallengeBook, ChallengeError, random_actions, random_phrase


def test_actions_rules():
    seen = set()
    for _ in range(2000):
        a = random_actions()
        assert len(a) == 4 and len(set(a)) == 4
        assert set(a) <= set(config.ALL_ACTIONS)
        assert ("close_eyes" in a) == ("open_eyes" in a)
        if "close_eyes" in a:
            assert a[a.index("close_eyes") + 1] == "open_eyes"
        seen.add(tuple(a))
    assert len(seen) == 60           # every valid ordering occurs: 24 pose-only + 6 pose pairs x 6 unit orders


def test_phrase():
    p = random_phrase()
    digits = p.split()
    assert len(digits) == config.PHRASE_DIGITS and all(d.isdigit() for d in digits)
    assert all(a != b for a, b in zip(digits, digits[1:]))
    assert len({random_phrase() for _ in range(50)}) > 45


def test_token_sign_and_single_use():
    book = ChallengeBook()
    tok, att = book.issue("login", "alice")
    assert book.resolve(tok) is att
    body, sig = tok.split(".")
    forged = body + "." + ("A" * len(sig))
    with pytest.raises(ChallengeError) as e:
        book.resolve(forged)
    assert e.value.code == "invalid_challenge"
    with pytest.raises(ChallengeError):
        ChallengeBook().resolve(tok)          # a different server key cannot validate it
    book.burn(att)
    with pytest.raises(ChallengeError) as e:
        book.resolve(tok)
    assert e.value.code == "challenge_used" and e.value.status == 409


def test_expiry_and_extend():
    t = [1000.0]
    book = ChallengeBook(ttl_s=90, clock=lambda: t[0])
    tok, att = book.issue("enroll", "bob")
    assert len(att.phrases) == config.ENROLL_PHRASES
    t[0] += 80
    book.extend(att)
    t[0] += 80
    assert book.resolve(tok) is att
    t[0] += 11
    with pytest.raises(ChallengeError) as e:
        book.resolve(tok)
    assert e.value.code == "challenge_expired"
    with pytest.raises(ChallengeError) as e:
        book.resolve(tok)
    assert e.value.code == "challenge_used"
