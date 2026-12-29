"""Repository locations.

The defaults assume a source checkout (run in place or ``pip install -e .``). ``DRUMGEN_ROOT`` overrides the
repository root and ``DRUMGEN_DATA`` the data folder; both are read once, at import.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("DRUMGEN_ROOT") or Path(__file__).resolve().parents[2])
DATA_DIR = Path(os.environ.get("DRUMGEN_DATA") or REPO_ROOT / "data")
CONFIGS = REPO_ROOT / "configs"
EVAL_SETS = REPO_ROOT / "eval_sets"
