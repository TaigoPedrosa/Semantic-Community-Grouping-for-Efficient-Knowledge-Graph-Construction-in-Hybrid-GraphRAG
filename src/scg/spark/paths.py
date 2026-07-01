from __future__ import annotations

import os
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]  # .../src  (holds the scg package)


def ensure_scg_on_path() -> str:
    root = str(SRC_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    existing = os.environ.get("PYTHONPATH", "")
    if root not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = os.pathsep.join([root, existing]).strip(os.pathsep)
    return os.environ["PYTHONPATH"]
