"""Platform boundary checks runnable without a Windows host or real credentials."""
import ctypes
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from transiroyt import config, credentials, dubbing_media, reference_conversion, tts


class Function:
    def __init__(self, call):
        self.call = call

    def __call__(self, *args):
        return self.call(*args)


class Vault:
    def __init__(self):
        self.items = {}
        self.allocations = []
        self.freed = []
        self.error = 0
        self.CredWriteW = Function(self.write)
        self.CredReadW = Function(self.read)
        self.CredDeleteW = Function(self.delete)
        self.CredFree = Function(self.freed.append)

    def write(self, pointer, flags):
        item = ctypes.cast(pointer, ctypes.POINTER(credentials._WindowsCredential)).contents
        self.items[item.TargetName] = ctypes.string_at(item.CredentialBlob, item.CredentialBlobSize)
        assert item.Type == 1 and item.Persist == 2
        return 1

    def read(self, target, kind, flags, result):
        if target not in self.items:
            self.error = 1168
            return 0
        data = self.items[target]
        blob = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        item = credentials._WindowsCredential(CredentialBlobSize=len(data), CredentialBlob=blob)
        pointer = ctypes.pointer(item)
        self.allocations.append((blob, item, pointer))
        ctypes.cast(result, ctypes.POINTER(ctypes.POINTER(credentials._WindowsCredential)))[0] = pointer
        return 1

    def delete(self, target, kind, flags):
        if self.items.pop(target, None) is None:
            self.error = 1168
            return 0
        return 1


def test_windows_vault_roundtrip_scope_and_missing(monkeypatch, tmp_path):
    vault = Vault()
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *args, **kwargs: vault, raising=False)
    monkeypatch.setattr(ctypes, 'get_last_error', lambda: vault.error, raising=False)
    store = credentials.WindowsCredentials(tmp_path)
    assert store.get('missing') is None
    store.put('api-key', '秘密🔑')
    assert store.get('api-key') == '秘密🔑'
    assert len(vault.freed) == 2  # Verification and explicit read both release OS memory.
    assert credentials.WindowsCredentials(tmp_path / 'other').get('api-key') is None
    store.delete('api-key')
    store.delete('api-key')
    assert store.get('api-key') is None
    with pytest.raises(credentials.CredentialError, match='上限'):
        store.put('oversized', 'x' * 2561)


def test_windows_vault_propagates_os_errors(monkeypatch, tmp_path):
    vault = Vault()
    vault.CredReadW = Function(lambda *args: 0)
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *args, **kwargs: vault, raising=False)
    monkeypatch.setattr(ctypes, 'get_last_error', lambda: 5, raising=False)
    with pytest.raises(credentials.CredentialError, match='5'):
        credentials.WindowsCredentials(tmp_path).get('api-key')


def test_windows_private_json_without_posix_fchmod(monkeypatch, tmp_path):
    monkeypatch.setattr(credentials.sys, 'platform', 'win32')
    monkeypatch.setattr(credentials.os, 'fchmod', lambda *args: pytest.fail('POSIX fchmod on Windows'), raising=False)
    path = tmp_path / 'settings.json'
    credentials.write_private_json(path, {'name': '日本語'})
    assert json.loads(path.read_text()) == {'name': '日本語'}
    assert not path.with_suffix('.tmp').exists()


def test_windows_data_and_worker_locations(monkeypatch, tmp_path):
    monkeypatch.setattr(config.sys, 'platform', 'win32')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'Local'))
    monkeypatch.delenv('TRANSIROYT_TTS_PYTHON', raising=False)
    monkeypatch.delenv('TRANSIROYT_INDEXTTS_PYTHON', raising=False)
    settings = config.Settings(root=tmp_path)
    assert settings.data == tmp_path / 'Local/TransiroYT'
    assert settings.device == 'auto'
    assert tts.tts_python(settings) == tmp_path / '.local/file-workers/Scripts/python.exe'
    for relative in ('runtime/workers/python.exe', 'runtime/indextts/python.exe'):
        executable = tmp_path / relative
        executable.parent.mkdir(parents=True)
        executable.touch()
    assert tts.tts_python(settings) == tmp_path / 'runtime/workers/python.exe'
    assert reference_conversion.converter_python(settings) == tmp_path / 'runtime/indextts/python.exe'


@pytest.mark.asyncio
@pytest.mark.parametrize('codec,pixels,expected', [('h264', 'yuv420p', 'copy'),
                                                   ('hevc', 'yuv420p10le', 'h264_mf'),
                                                   ('av1', 'yuv420p', 'h264_mf')])
async def test_windows_mediafoundation_output(monkeypatch, codec, pixels, expected):
    async def probe(*args, **kwargs):
        return json.dumps({'streams': [{'codec_name': codec, 'pix_fmt': pixels}]}).encode()
    monkeypatch.setattr(dubbing_media.sys, 'platform', 'win32')
    monkeypatch.setattr(dubbing_media, 'run_process', probe)
    args = await dubbing_media.video_output_args(SimpleNamespace())
    assert args[:2] == ['-c:v', expected]
    if expected == 'h264_mf':
        assert args[args.index('-pix_fmt') + 1] == 'nv12'
        assert args[-2:] == ['-tag:v', 'avc1']


@pytest.mark.asyncio
async def test_windows_process_group_timeout_kills_children(monkeypatch):
    import asyncio

    from transiroyt import process

    spawns = []

    class Child:
        pid = 42
        returncode = None

        async def communicate(self, data):
            raise TimeoutError

        async def wait(self):
            return 1

    async def spawn(*args, **kwargs):
        spawns.append((args, kwargs))
        return Child()

    monkeypatch.setattr(process.sys, 'platform', 'win32')
    monkeypatch.setattr(process.subprocess, 'CREATE_NO_WINDOW', 0x08000000, raising=False)
    monkeypatch.setattr(process.subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x200, raising=False)
    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    with pytest.raises(TimeoutError):
        await process.run_process('yt-dlp', process_group=True)
    assert spawns[0][1]['start_new_session'] is False
    assert spawns[0][1]['creationflags'] == 0x08000200
    assert spawns[1][0] == ('taskkill', '/PID', '42', '/T', '/F')


def test_windows_kernel_builds_dll(monkeypatch, tmp_path):
    import runpy
    from pathlib import Path

    build = runpy.run_path(str(Path(__file__).parents[1] / 'scripts/build_native_audio.py'))['build']
    calls = []

    def rustc(args, **kwargs):
        calls.append(args)
        Path(args[-1]).write_bytes(b'built DLL')

    (tmp_path / 'backend/transiroyt').mkdir(parents=True)
    monkeypatch.setattr(config.sys, 'platform', 'win32')
    monkeypatch.setattr(subprocess, 'run', rustc)
    target = build(tmp_path)
    assert target.name == '_audio_native.dll'
    assert target.read_bytes() == b'built DLL'
    assert '--crate-type=cdylib' in calls[0]
    assert not target.with_suffix('.dll.tmp').exists()


@pytest.mark.asyncio
async def test_cancel_speaker_analysis_stops_worker(monkeypatch, tmp_path):
    import asyncio

    from transiroyt import speaker_diarization

    started = asyncio.Event()

    class Child:
        returncode = None
        killed = waited = False

        async def communicate(self, data):
            started.set()
            await asyncio.Future()

        def kill(self):
            self.killed = True

        async def wait(self):
            self.waited = True
            self.returncode = -1

    child = Child()

    async def spawn(*args, **kwargs):
        return child

    monkeypatch.setattr(asyncio, 'create_subprocess_exec', spawn)
    worker = speaker_diarization.EmbeddingWorker(config.Settings(root=tmp_path))
    task = asyncio.create_task(worker._run('speaker_embedding.py', {}, 'failed'))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert child.killed and child.waited


@pytest.mark.skipif(sys.platform != 'win32', reason='Requires the Windows credential vault')
def test_native_windows_credential_vault(tmp_path):
    import uuid

    store = credentials.WindowsCredentials(tmp_path)
    account = uuid.uuid4().hex
    try:
        assert store.get(account) is None
        store.put(account, 'TransiroYT-日本語-🔑')
        assert store.get(account) == 'TransiroYT-日本語-🔑'
    finally:
        store.delete(account)
    assert store.get(account) is None


def test_windows_model_status_uses_torch_tokenizer_and_codec(monkeypatch, tmp_path):
    import huggingface_hub
    from transiroyt import file_jobs, torch_tts
    from transiroyt.gemma_audio import GemmaUnavailable

    settings = config.Settings(root=tmp_path, data=tmp_path / 'data')
    for relative in ('runtime/workers/python.exe', 'scripts/irodori_worker.py',
                     'data/models/whisper/large-v3-turbo.pt'):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.delenv('TRANSIROYT_TTS_PYTHON', raising=False)
    monkeypatch.setattr(file_jobs, 'separation_ready', lambda _: False)
    monkeypatch.setattr(file_jobs, 'reference_conversion_ready', lambda _: False)
    monkeypatch.setattr('transiroyt.gemma_audio.llama_server_binary', lambda: (_ for _ in ()).throw(GemmaUnavailable()))
    missing = set()
    monkeypatch.setattr(huggingface_hub, 'try_to_load_from_cache',
                        lambda repo, filename, **kwargs: None if (repo, filename) in missing else '/cached')
    monkeypatch.setattr(config.sys, 'platform', 'win32')
    status = file_jobs.model_status(settings)
    assert status['tts_tool'] and status['tts_model'] and status['speech_check_model']
    assert not status['coreml'] and not status['coreml_tool']
    missing.add((torch_tts.CODEC_REPO, 'weights.pth'))
    assert not file_jobs.model_status(settings)['tts_model']
