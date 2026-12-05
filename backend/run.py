r"""Start DualKey: python backend/run.py  (localhost:8600 by default).

Env: DUALKEY_HOST (default 127.0.0.1), DUALKEY_PORT (default 8600), DUALKEY_KEY (optional AES key),
DUALKEY_DATA_DIR (optional, default %APPDATA%\DualKey). Binding to a non-loopback host also needs
DUALKEY_ALLOW_REMOTE=1, otherwise the API still answers only this computer.

Everything the server reports (startup, model loading, every unexpected error with its full traceback, and hard
crashes inside native libraries) is written to <data dir>\logs\server.log, so a failure is never lost when the
window closes. While the server runs, Windows is asked not to go to sleep on its own (released on exit).
"""
import faulthandler
import logging
import logging.handlers
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn  # noqa: E402

from dualkey import config  # noqa: E402
from dualkey.app import create_app  # noqa: E402


def setup_logging() -> Path:
    log_dir = config.data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "server.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    file_h = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file_h.setFormatter(fmt)
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers[:] = [file_h, console]
    for noisy in ("uvicorn.access", "httpx", "numba", "matplotlib", "speechbrain", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # hard crashes inside C libraries (onnxruntime, torch, mediapipe) bypass Python logging; dump them too
    crash = open(log_dir / "crash.log", "a", encoding="utf-8")  # noqa: SIM115 - must stay open for the process
    faulthandler.enable(crash)
    sys.excepthook = lambda t, v, tb: logging.getLogger("dualkey").critical("Uncaught error", exc_info=(t, v, tb))
    return path


def no_console_freeze() -> None:
    """Turn off QuickEdit for this window only. With QuickEdit on, one click inside the black server window starts a
    text selection and Windows pauses the whole server the next time it prints, so the website hangs until Esc."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        handle = k32.GetStdHandle(-10)                      # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if k32.GetConsoleMode(handle, ctypes.byref(mode)):
            ENABLE_QUICK_EDIT, ENABLE_EXTENDED_FLAGS = 0x0040, 0x0080
            k32.SetConsoleMode(handle, (mode.value & ~ENABLE_QUICK_EDIT) | ENABLE_EXTENDED_FLAGS)
    except Exception:  # noqa: BLE001 - no console (e.g. started hidden): nothing to fix
        pass


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while the server runs (no settings are changed; it ends with the process)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # noqa: BLE001 - optional comfort feature
        pass


if __name__ == "__main__":
    host = os.environ.get("DUALKEY_HOST", "127.0.0.1")
    port = int(os.environ.get("DUALKEY_PORT", "8600"))
    log_path = setup_logging()
    log = logging.getLogger("dualkey")
    log.info("DualKey starting on http://%s:%s  (models load in the background; see /api/health)", host, port)
    log.info("Log file: %s", log_path)
    no_console_freeze()
    keep_awake(True)
    try:
        uvicorn.run(create_app(), host=host, port=port, log_level="warning", access_log=False, log_config=None)
    finally:
        keep_awake(False)
        log.info("DualKey stopped")
