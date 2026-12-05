import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Tests never touch the real %APPDATA%\DualKey store.
_TMP = tempfile.mkdtemp(prefix="dualkey_test_")
os.environ["DUALKEY_DATA_DIR"] = _TMP
os.environ.pop("DUALKEY_KEY", None)
