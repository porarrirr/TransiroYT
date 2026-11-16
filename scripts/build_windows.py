"""Build an isolated Windows x64 preview folder with private Python runtimes.

Run on Windows, with uv, Git and the Rust MSVC toolchain installed. Native
tools are supplied explicitly; this script never downloads an arbitrary FFmpeg.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPSTREAMS = {
    "Irodori-TTS": ("https://github.com/Aratako/Irodori-TTS.git", "89f9d8fbd4d51ea019867ee1197725ede1df13c5"),
    "index-tts": ("https://github.com/index-tts/index-tts.git", "d9e41aac89fd00b3d71497fddb287b7f24613712"),
}


def run(*args, **kwargs):
    return subprocess.run(list(map(str, args)), check=True, **kwargs)


def validate_tools(directory):
    for name in ("ffmpeg.exe", "ffprobe.exe", "node.exe", "llama-server.exe"):
        if not (directory / name).is_file():
            raise ValueError(f"Missing native tool: {directory / name}")
    # Windows builds commonly enable GPL/nonfree. Reject those inputs rather
    # than silently changing the distribution's licensing requirements.
    configuration = subprocess.check_output(
        [str(directory / "ffmpeg.exe"), "-buildconf"], stderr=subprocess.STDOUT, text=True)
    if "--enable-gpl" in configuration or "--enable-nonfree" in configuration:
        raise ValueError("FFmpeg must be built without GPL and nonfree components")
    if not (directory / "licenses").is_dir() or not (directory / "REBUILDING.md").is_file():
        raise ValueError("Tools need licenses/ and REBUILDING.md with source/rebuild instructions")
    return configuration


def install_python(destination, version, downloads):
    install_dir = downloads / destination.name
    run("uv", "python", "install", version, "--install-dir", install_dir,
        "--no-bin", "--no-registry")
    candidates = list(install_dir.glob("*/python.exe"))
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one Windows Python in {install_dir}: {candidates}")
    shutil.copytree(candidates[0].parent, destination)
    return destination / "python.exe"


def remove_readonly(function, path, error):
    if not isinstance(error, PermissionError):
        raise error
    os.chmod(path, stat.S_IWRITE)
    function(path)


def build(output, tools):
    if sys.platform != "win32":
        raise ValueError("Build on Windows x64; macOS cannot validate Windows executables")
    if output.exists():
        raise ValueError("Choose a new output directory; existing builds are never overwritten")
    configuration = validate_tools(tools)
    output.mkdir(parents=True)
    # Use the same audited product allowlist as the public exporter. Read the
    # working tree here so that preview builds can validate uncommitted fixes.
    from export_public import public_path
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT)
    for raw in tracked.split(b"\0"):
        if not raw:
            continue
        name = raw.decode()
        target = public_path(name)
        if target is None or name.startswith("tests/"):
            continue
        source = ROOT / name
        if source.is_symlink():
            raise ValueError(f"Unexpected product symlink: {name}")
        destination = output / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    shutil.copytree(tools, output / "bin")
    (output / "bin/ffmpeg-buildconf.txt").write_text(configuration, encoding="utf-8")
    downloads = output.parent / (output.name + "-python-downloads")
    if downloads.exists():
        raise ValueError(f"Temporary Python download directory already exists: {downloads}")
    api = install_python(output / "runtime/python", "3.12", downloads)
    workers = install_python(output / "runtime/workers", "3.11", downloads)
    index = install_python(output / "runtime/indextts", "3.11", downloads)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    run("uv", "pip", "install", "--python", api, *project["project"]["dependencies"])
    run("uv", "pip", "install", "--python", workers, "-r", ROOT / "requirements-windows-workers.txt")
    for name, (url, revision) in UPSTREAMS.items():
        source = output / "third_party" / name
        run("git", "clone", "--no-checkout", url, source)
        run("git", "-C", source, "checkout", "--detach", revision)
        shutil.rmtree(source / ".git", onexc=remove_readonly)
    run(api, "-B", output / "scripts/prepare_windows_irodori.py", output / "third_party/Irodori-TTS")
    run("uv", "pip", "install", "--python", index, output / "third_party/index-tts")
    # Keep upstream source and licenses alongside the private runtimes.
    run(api, "-B", output / "scripts/build_native_audio.py")
    run(api, "-B", "-c", "import tkinter; import fastapi; import uvicorn")
    framework = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319"
    run(framework / "csc.exe", "/nologo", "/target:winexe", "/reference:System.Windows.Forms.dll",
        f"/out:{output / 'TransiroYT.exe'}", output / "windows/Launcher.cs")
    worker_imports = "import torch, torchaudio, transformers, speechbrain, whisper, dacvae"
    run(workers, "-B", "-c", worker_imports)
    inference_env = {**os.environ, "PYTHONPATH": str(output / "third_party/Irodori-TTS"),
                     "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    run(workers, "-B", "-c", "from irodori_tts.inference_runtime import InferenceRuntime", env=inference_env)
    run(index, "-B", "-c", "from indextts.infer_v2_5 import IndexTTS2")
    env = {**os.environ, "PYTHONPATH": str(output / "backend"), "PYTHONDONTWRITEBYTECODE": "1"}
    run(api, "-B", "-c", "from transiroyt.native_audio import frame_energies; assert frame_energies(b'\\x00\\x80\\xff\\x7f',2)==[2147418113]", env=env)
    for label, python in (("api", api), ("workers", workers), ("indextts", index)):
        inventory = subprocess.check_output(["uv", "pip", "freeze", "--python", str(python)], text=True)
        (output / "distribution" / f"windows-{label}-packages.txt").write_text(inventory, encoding="utf-8")
    (output / "windows-preview.json").write_text(json.dumps({
        "version": project["project"]["version"], "platform": "windows-x64",
        "channel": "development-preview", "signed": False,
        "upstreams": {name: revision for name, (_, revision) in UPSTREAMS.items()},
    }, indent=2), encoding="utf-8")
    (output / "distribution.json").write_text(json.dumps({
        "version": project["project"]["version"], "platform": "windows-x64",
        "channel": "preview",
    }), encoding="utf-8")
    run(api, "-B", output / "scripts/verify_windows_runtime.py", "--root", output,
        "--work", output.parent / (output.name + "-verification"))
    shutil.rmtree(downloads)
    print(f"Windows preview: {output / 'TransiroYT.exe'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tools-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        build(args.output.resolve(), args.tools_dir.resolve())
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
