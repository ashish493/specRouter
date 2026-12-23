"""Project paths, and cache/temp locations kept inside the project.

On the laptop every cache and temp file must stay on D: (the project drive),
because Windows defaults point at C:. Importing this module sets those
variables for the current process and any subprocess it starts, unless they
are already set. On Kaggle the defaults are fine, so nothing is changed there.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache"
TMP = ROOT / ".tmp"

ON_KAGGLE = Path("/kaggle").is_dir()


def _set_local_caches() -> None:
    if ON_KAGGLE:
        return
    defaults = {
        "HF_HOME": CACHE / "huggingface",
        "PIP_CACHE_DIR": CACHE / "pip",
        "MPLCONFIGDIR": CACHE / "matplotlib",
        "TMP": TMP,
        "TEMP": TMP,
        "TMPDIR": TMP,
    }
    for key, path in defaults.items():
        if key not in os.environ:
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)


_set_local_caches()
