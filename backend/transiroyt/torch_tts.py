"""Windows Irodori PyTorch engine, with the same reference and duration contract."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time

from .tts import tts_python

TTS_IDENTITY = "irodori-torch-ccc78f5-mf-fp32-v1"
MODEL_REPO = "Aratako/Irodori-TTS-v4.1-Small-MF"
MODEL_REVISION = "ccc78f5d480b6e51b69b2d5042a14c4da04fea6e"
MODEL_FILES = ("model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
CODEC_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim"
CODEC_REVISION = "47376ee24834d7a05a48ebabfe3cde29b3c5e214"


def model_ready(settings):
    from huggingface_hub import try_to_load_from_cache

    cache = settings.data / "models/huggingface"
    files = [(MODEL_REPO, MODEL_REVISION, name) for name in MODEL_FILES]
    files.append((CODEC_REPO, CODEC_REVISION, "weights.pth"))
    return all(isinstance(try_to_load_from_cache(repo, name, revision=revision, cache_dir=cache), str)
               for repo, revision, name in files)


class TorchTTS:
    identity = TTS_IDENTITY
    capacity = 1

    def __init__(self, settings, *, allow_download=False, download_progress=None, workers=None):
        self.settings = settings
        self.allow_download = allow_download
        self.download_progress = download_progress
        self.process = self.log = self.preparation = None
        self.lock = asyncio.Lock()

    def preload(self):
        if self.preparation is None:
            self.preparation = asyncio.create_task(self._request({"op": "prepare"}))
        return self.preparation

    async def synthesize(self, text, duration, output, reference=None, *, seconds, **kwargs):
        if reference is None:
            raise ValueError("ファイル吹き替えには本人の参照音声が必要です")
        await asyncio.shield(self.preload())
        return await self._request({"op": "synthesize", "text": text,
                                   "voice": kwargs.get("voice") or self.settings.voice,
                                   "reference": str(reference), "output": str(output),
                                   "seconds": seconds, "steps": kwargs.get("steps") or self.settings.steps,
                                   "seed": kwargs.get("seed")})

    async def _request(self, request):
        async with self.lock:
            if self.process is None:
                self.log = (self.settings.data / "torch-tts.log").open("a", encoding="utf-8")
                env = {**os.environ, "PYTHONUTF8": "1"}
                self.process = await asyncio.create_subprocess_exec(
                    str(tts_python(self.settings)), "-B", "-u",
                    str(self.settings.root / "scripts/irodori_worker.py"),
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=self.log, env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                if self.download_progress and request["op"] == "prepare":
                    self.download_progress({"resource": "coreml", "state": "preparing",
                                            "downloaded": 0, "total": None})
                body = request | {"cache": str(self.settings.data / "models/huggingface"),
                                  "download": self.allow_download, "device": self.settings.device}
                self.process.stdin.write((json.dumps(body, ensure_ascii=False) + "\n").encode())
                await self.process.stdin.drain()
                raw = await asyncio.wait_for(self.process.stdout.readline(), 3600)
                result = json.loads(raw) if raw else {"error": "worker exited; torch-tts.logを確認してください"}
                if not result.get("ok"):
                    raise RuntimeError(result.get("error", "音声生成に失敗しました"))
                if self.download_progress and request["op"] == "prepare":
                    self.download_progress({"resource": "coreml", "state": "ready",
                                            "downloaded": 0, "total": None, "updated_at": time.time()})
                return result
            except BaseException:
                await self._stop()
                self.preparation = None
                raise

    async def _stop(self):
        if self.process and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        self.process = None
        if self.log:
            self.log.close()
            self.log = None

    async def close(self):
        if self.preparation and not self.preparation.done():
            self.preparation.cancel()
            await asyncio.gather(self.preparation, return_exceptions=True)
        await self._stop()
        self.preparation = None
