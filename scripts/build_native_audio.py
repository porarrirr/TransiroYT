"""Build the dependency-free Rust PCM kernel for development and app bundling."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(root=ROOT, *, force=False):
    suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    target = root / "backend/transiroyt" / ("_audio_native" + suffix)
    source = root / "scripts/native_audio/lib.rs"
    if not force and target.is_file() and source.is_file() and target.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return target
    temporary = target.with_suffix(f"{suffix}.{os.getpid()}.tmp")
    try:
        subprocess.run(["rustc", "--edition=2021", "--crate-type=cdylib", "--crate-name=transiroyt_audio",
                        "-C", "opt-level=3", "-C", "panic=abort", str(source), "-o", str(temporary)], check=True)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    print(build())
