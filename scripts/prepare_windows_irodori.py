"""Apply the reviewed Windows inference-only patch to a staged Irodori copy.

Never run this against the development clone. The source is pinned by the
Windows builder; fail if its watermark-loading boundary no longer matches.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ORIGINAL = '''    def _load_backend(*, device: str, model_type: str):
        try:
            import silentcipher'''
PATCHED = '''    def _load_backend(*, device: str, model_type: str):
        # TransiroYT: generated file dubbing does not load/apply SilentCipher.
        import os
        if os.environ.get("TRANSIROYT_DISABLE_WATERMARK") == "1":
            return None
        try:
            import silentcipher'''


def prepare(source):
    path = Path(source) / "irodori_tts/watermark.py"
    text = path.read_text(encoding="utf-8")
    if text.count(ORIGINAL) != 1:
        raise ValueError("Pinned Irodori watermark source changed; review the Windows patch before building")
    path.write_text(text.replace(ORIGINAL, PATCHED), encoding="utf-8")
    (Path(source) / "TRANSIROYT-WINDOWS-CHANGES.txt").write_text(
        "Based on Aratako/Irodori-TTS 89f9d8fbd4d51ea019867ee1197725ede1df13c5 (MIT).\n"
        "irodori_tts/watermark.py: skip SilentCipher loading when the TransiroYT worker sets\n"
        "TRANSIROYT_DISABLE_WATERMARK=1. No model weights or synthesis parameters changed.\n",
        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Staged Irodori-TTS directory, never the developer clone")
    prepare(parser.parse_args().source)
