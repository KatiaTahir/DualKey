r"""Local admin for the DualKey template store (%APPDATA%\DualKey). No HTTP route exposes these actions.

    python backend\manage.py list            usernames + enrollment time (never the templates)
    python backend\manage.py delete alice    remove one user
    python backend\manage.py stats           anonymous counters
    python backend\manage.py reset-stats     set the live scoreboard back to 0 (enrolled users are kept)
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dualkey.store import TemplateStore, normalize_username  # noqa: E402


def main(argv):
    if not argv or argv[0] not in ("list", "delete", "stats", "reset-stats"):
        print(__doc__)
        return 2
    s = TemplateStore()
    try:
        if argv[0] == "list":
            rows = s._db.execute("SELECT username, created, face_frames, voice_phrases FROM users ORDER BY created").fetchall()
            for u, t, f, v in rows:
                print(f"{u:32s} {time.strftime('%Y-%m-%d %H:%M', time.localtime(t))}  face frames {f}, phrases {v}")
            print(f"{len(rows)} user(s) in {s.db_path}")
        elif argv[0] == "delete":
            if len(argv) != 2:
                print("usage: manage.py delete <username>")
                return 2
            print("deleted" if s.delete(normalize_username(argv[1])) else "no such user")
        elif argv[0] == "reset-stats":
            s.reset_counters()
            print("scoreboard reset to 0; restart the server if it is running")
        else:
            print(s.counters())
    finally:
        s.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
