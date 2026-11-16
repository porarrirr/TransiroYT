"""Exercise the packaged Windows runtime and actual media pipeline, without models."""
from __future__ import annotations

import argparse
import array
import asyncio
import json
import os
import subprocess
import sys
import wave
from pathlib import Path


async def verify(root, work):
    if sys.platform != "win32":
        raise RuntimeError("This validation must run on Windows")
    if work.exists():
        raise ValueError("Choose a new verification work directory")
    work.mkdir(parents=True)
    sys.path[:0] = [str(root), str(root / "backend")]
    os.environ["PATH"] = str(root / "bin") + os.pathsep + os.environ.get("PATH", "")
    from transiroyt.app import create_app
    from transiroyt.config import Settings
    from transiroyt.dubbing_media import mux
    from transiroyt.installation import check_consumer_runtime

    from windows.desktop import configure_tk

    settings = Settings(root=root, data=work / "data")
    settings.data.mkdir()
    check_consumer_runtime(settings)
    create_app(settings)
    configure_tk(root)
    import tkinter
    window = tkinter.Tk()
    window.withdraw()
    window.update()
    window.destroy()
    if not (root / "runtime/python/pythonw.exe").is_file():
        raise RuntimeError("Windowed Python is missing")
    for binary, option in (("node.exe", "--version"), ("llama-server.exe", "--version"),
                           ("ffprobe.exe", "-version")):
        subprocess.run([str(root / "bin" / binary), option], check=True, timeout=30,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ffmpeg = str(root / "bin/ffmpeg.exe")
    source = work / "odd-size.mkv"
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=size=63x47:rate=5", "-t", "0.4", "-c:v", "ffv1", str(source)], check=True)
    tracks = {}
    for name, sample in (("background", 0), ("vocals", 0), ("gain", 32767), ("dub", 100)):
        path = work / (name + ".wav")
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            audio.writeframes(array.array("h", [sample] * 19200).tobytes())
        tracks[name] = path
    output = work / "output.mp4"
    await mux(source, tracks["dub"], output, 1.0, 1, vocals=tracks["vocals"],
              background=tracks["background"], speech_gain=tracks["gain"])
    streams = json.loads(subprocess.check_output([
        str(root / "bin/ffprobe.exe"), "-v", "error", "-show_streams", "-of", "json", str(output)]))["streams"]
    if not any(s["codec_type"] == "video" and s["codec_name"] == "h264" for s in streams):
        raise RuntimeError("H.264 video track missing")
    if not any(s["codec_type"] == "audio" and s["codec_name"] == "aac" for s in streams):
        raise RuntimeError("AAC audio track missing")
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(output),
                    "-f", "null", "-"], check=True)
    (work / "result.json").write_text(json.dumps({"synthetic_media": "passed", "streams": streams}, indent=2), encoding="utf-8")
    print("Windows runtime, Tk and synthetic H.264/AAC mux/decode checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(verify(args.root.resolve(), args.work.resolve()))
