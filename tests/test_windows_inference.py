"""Cross-platform protocol checks; real Windows GPU inference is a separate check."""
import hashlib
import sys
from types import SimpleNamespace

import pytest
from transiroyt import file_dubbing, speech_transcript, torch_tts, whisper_torch_model
from transiroyt.config import Settings
from transiroyt.dubbing_options import FileDubbingOptions


async def test_torch_worker_preserves_reference_duration_steps_and_seed(tmp_path, monkeypatch):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/irodori_worker.py").write_text('''import json, sys
for line in sys.stdin:
    request = json.loads(line)
    print(json.dumps({"ok": True, "received": request}), flush=True)
''')
    monkeypatch.setattr(torch_tts, "tts_python", lambda settings: sys.executable)
    tts = torch_tts.TorchTTS(Settings(root=tmp_path, data=tmp_path, device="auto"))
    try:
        result = await tts.synthesize("台詞", 1, tmp_path / "output.wav", reference=tmp_path / "own.wav",
                                      seconds=1.7, steps=10, seed=42)
        request = result["received"]
        assert request["reference"] == str(tmp_path / "own.wav")
        assert request["seconds"] == 1.7
        assert request["steps"] == 10
        assert request["seed"] == 42
        assert request["device"] == "auto"
        process = tts.process
    finally:
        await tts.close()
    assert process.returncode is not None
    assert tts.process is None


async def test_torch_worker_does_not_allow_missing_reference(tmp_path):
    tts = torch_tts.TorchTTS(Settings(data=tmp_path))
    with pytest.raises(ValueError, match="本人の参照"):
        await tts.synthesize("台詞", 1, tmp_path / "out.wav", seconds=1)
    assert tts.process is None


async def test_windows_cache_needs_no_symlink_privilege(tmp_path, monkeypatch):
    monkeypatch.setattr(file_dubbing, "sys", SimpleNamespace(platform="win32"))
    video = tmp_path / "動画.mp4"
    video.write_bytes(b"video identity")
    (tmp_path / "sub.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n")
    options = FileDubbingOptions(video=video, subtitles=tmp_path / "sub.srt", output=tmp_path / "out.mp4")
    dubber = file_dubbing.FileDubber(Settings(data=tmp_path / "data"), options, gemma=object())
    first = await dubber._work_directory("subtitles")
    assert first.is_dir()
    assert not first.is_symlink()
    assert first == await dubber._work_directory("subtitles")


async def test_windows_subtitles_use_whisper_timing(tmp_path, monkeypatch):
    monkeypatch.setattr(speech_transcript, "sys", SimpleNamespace(platform="win32"))
    async def recognize():
        return await speech_transcript.system_transcript("unused", tmp_path / "audio.wav", "en", timeout=1)
    class Transcriber:
        async def transcribe_timed(self, path, language, *, timeout):
            assert language == "en"
            return {"language": "en", "segments": [{"start": 0.0, "end": 1.0, "text": "Hello.",
                                                       "words": [{"start": 0.0, "end": 1.0, "word": "Hello."}]}]}
    result = await speech_transcript.reviewed_transcript(Transcriber(), recognize(), tmp_path / "audio.wav", "en", 1)
    assert result["language"] == "en"
    assert result["cues"][0].text == "Hello."


def test_whisper_download_rejects_wrong_hash_without_replacing_cache(tmp_path, monkeypatch):
    import httpx
    class Response:
        headers = {"content-length": "3"}
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def raise_for_status(self):
            pass
        def iter_bytes(self, size):
            yield b"bad"
    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: Response())
    with pytest.raises(RuntimeError, match="ハッシュ"):
        whisper_torch_model.fetch_model(tmp_path / "huggingface", lambda *_: None)
    assert not whisper_torch_model.model_path(tmp_path / "huggingface").exists()
    assert not list((tmp_path / "whisper").glob("*.part"))


def test_whisper_download_accepts_only_matching_bytes(tmp_path, monkeypatch):
    target = whisper_torch_model.model_path(tmp_path / "huggingface")
    target.parent.mkdir()
    target.write_bytes(b"existing model")
    monkeypatch.setattr(whisper_torch_model, "MODEL_SHA256", hashlib.sha256(b"existing model").hexdigest())
    states = []
    assert whisper_torch_model.fetch_model(tmp_path / "huggingface", lambda *args: states.append(args)) == target
    assert states == [("complete", 14, 14)]


def test_irodori_patch_is_explicit_and_rejects_changed_source(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/prepare_windows_irodori.py"
    spec = importlib.util.spec_from_file_location("prepare_windows_irodori", path)
    patcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patcher)
    source = tmp_path / "irodori_tts"
    source.mkdir()
    watermark = source / "watermark.py"
    watermark.write_text(patcher.ORIGINAL)
    patcher.prepare(tmp_path)
    assert "TRANSIROYT_DISABLE_WATERMARK" in watermark.read_text()
    assert "return None" in watermark.read_text()
    assert (tmp_path / "TRANSIROYT-WINDOWS-CHANGES.txt").is_file()
    with pytest.raises(ValueError, match="source changed"):
        patcher.prepare(tmp_path)
