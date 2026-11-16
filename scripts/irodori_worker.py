"""Persistent, pinned PyTorch Irodori inference; stdout is JSON lines only."""
from __future__ import annotations

import contextlib
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, os.getenv("TRANSIROYT_IRODORI_SOURCE", str(ROOT / "third_party/Irodori-TTS")))
os.environ["TRANSIROYT_DISABLE_WATERMARK"] = "1"


def prepare(request):
    import torch
    from huggingface_hub import snapshot_download
    from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey
    from transiroyt.torch_tts import (
        CODEC_REPO,
        CODEC_REVISION,
        MODEL_FILES,
        MODEL_REPO,
        MODEL_REVISION,
    )

    kwargs = {"cache_dir": request["cache"], "local_files_only": not request["download"]}
    directory = snapshot_download(MODEL_REPO, revision=MODEL_REVISION,
                                  allow_patterns=list(MODEL_FILES), **kwargs)
    codec = snapshot_download(CODEC_REPO, revision=CODEC_REVISION,
                              allow_patterns=["weights.pth"], **kwargs)
    device = request["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return InferenceRuntime.from_key(RuntimeKey(
        checkpoint=str(Path(directory) / "model.safetensors"), model_device=device,
        codec_repo=str(Path(codec) / "weights.pth"), codec_device=device,
        model_precision="fp32", codec_precision="fp32", compile_model=False))


def synthesize(runtime, request):
    import soundfile
    from irodori_tts.inference_runtime import SamplingRequest

    result = runtime.synthesize(SamplingRequest(
        text=request["text"], caption=request["voice"], ref_wav=request["reference"],
        seconds=request["seconds"], max_seconds=max(30.0, request["seconds"]),
        max_ref_seconds=70, num_steps=request["steps"], seed=request.get("seed")))
    audio = result.audio.detach().float().cpu().numpy()
    if audio.ndim == 2:
        audio = audio.T
    soundfile.write(request["output"], audio, result.sample_rate, subtype="PCM_16")
    return {"ok": True, "output": request["output"], "sample_rate": result.sample_rate,
            "seconds": len(audio) / result.sample_rate}


def main():
    runtime = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            # Upstream runtime prints human-readable loading/timing information.
            with contextlib.redirect_stdout(sys.stderr):
                if runtime is None:
                    runtime = prepare(request)
                reply = {"ok": True} if request["op"] == "prepare" else synthesize(runtime, request)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
