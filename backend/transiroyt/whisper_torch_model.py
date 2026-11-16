"""Official OpenAI Whisper turbo checkpoint for platforms without MLX."""
from __future__ import annotations

import hashlib
import os

MODEL_SHA256 = "aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a"
MODEL_URL = f"https://openaipublic.azureedge.net/main/whisper/models/{MODEL_SHA256}/large-v3-turbo.pt"
MODEL_IDENTITY = f"openai-whisper-large-v3-turbo:{MODEL_SHA256}"


def model_path(cache):
    return cache.parent / "whisper/large-v3-turbo.pt"


def fetch_model(cache, report):
    import httpx

    target = model_path(cache)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        with target.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest == MODEL_SHA256:
            report("complete", target.stat().st_size, target.stat().st_size)
            return target
        raise RuntimeError("Whisperモデルのハッシュが一致しません。既存ファイルは保持しました。")
    temporary = target.with_name(f".{target.name}.{os.getpid()}.part")
    digest, downloaded = hashlib.sha256(), 0
    try:
        with httpx.stream("GET", MODEL_URL, follow_redirects=True, timeout=60, trust_env=False) as response:
            response.raise_for_status()
            total = int(response.headers["content-length"]) if "content-length" in response.headers else None
            with temporary.open("wb") as handle:
                for block in response.iter_bytes(1 << 20):
                    handle.write(block)
                    digest.update(block)
                    downloaded += len(block)
                    report("downloading", downloaded, total)
        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("Whisperモデルのハッシュが一致しません。")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    report("complete", downloaded, downloaded)
    return target
