"""Python of the dedicated file-dubbing analysis environment (PyTorch and MLX)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import Settings


def tts_python(settings: Settings) -> Path:
    relative = ".local/file-workers/Scripts/python.exe" if sys.platform == "win32" else ".local/file-workers/bin/python"
    bundled = settings.root / "runtime/workers/python.exe"
    default = bundled if sys.platform == "win32" and bundled.is_file() else settings.root / relative
    return Path(os.getenv("TRANSIROYT_TTS_PYTHON", default))
