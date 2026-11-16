"""Windows CPU/CUDA Kim separator, approved window settings and pinned weights."""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))


def main():
    request = json.load(sys.stdin)
    import soundfile
    import torch
    from transiroyt.mel_roformer.separation import SAMPLE_RATE, separate_stream
    from transiroyt.mel_roformer.torch_model import MelRoFormer

    device = os.getenv("TRANSIROYT_DEVICE", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MelRoFormer().load_checkpoint(request["model"]).to(device).eval()
    with torch.inference_mode(), soundfile.SoundFile(request["audio"]) as source, \
            soundfile.SoundFile(request["vocals"], "w", SAMPLE_RATE, 2, "FLOAT") as vocals, \
            soundfile.SoundFile(request["background"], "w", SAMPLE_RATE, 2, "FLOAT") as background:
        separate_stream(source, vocals, background,
                        lambda audio: model(torch.from_numpy(audio).to(device)).cpu().numpy())
    print(json.dumps({"ok": True}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        sys.exit(1)
