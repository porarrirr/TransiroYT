"""The Windows desktop uses the real private API and owns its child process."""
import importlib.util
import json
import sys
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

# pytest's configured Python path points at backend, not the repository root.
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('windows_client', ROOT / 'windows/client.py')
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


def test_windows_data_stays_outside_resources(monkeypatch, tmp_path):
    monkeypatch.delenv('TRANSIROYT_DATA_DIR', raising=False)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    assert client.data_directory() == tmp_path / 'TransiroYT'


def test_launch_environment_selects_bundled_tools(monkeypatch, tmp_path):
    monkeypatch.delenv('TRANSIROYT_TTS_PYTHON', raising=False)
    monkeypatch.delenv('TRANSIROYT_INDEXTTS_PYTHON', raising=False)
    for relative in ('runtime/workers/python.exe', 'runtime/indextts/python.exe'):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.touch()
    env = client.launch_environment(tmp_path, tmp_path / 'data')
    assert env['TRANSIROYT_DATA_DIR'] == str(tmp_path / 'data')
    assert env['TRANSIROYT_TTS_PYTHON'] == str(tmp_path / 'runtime/workers/python.exe')
    assert env['TRANSIROYT_INDEXTTS_PYTHON'] == str(tmp_path / 'runtime/indextts/python.exe')
    assert env['PYTHONDONTWRITEBYTECODE'] == '1'


def test_request_authenticates_and_encodes_json(monkeypatch, tmp_path):
    backend = client.Backend(tmp_path)
    backend.base_url, backend.token = 'http://127.0.0.1:1234', 'local-secret'
    observed = []
    def respond(request, timeout):
        observed.append(request)
        return BytesIO(b'{"job":{"id":"123"}}')
    monkeypatch.setattr(client, 'urlopen', respond)
    assert backend.request('POST', '/api/file-dubbing', {'video': '日本語.mp4'}) == {'job': {'id': '123'}}
    request = observed[0]
    assert request.get_header('Authorization') == 'Bearer local-secret'
    assert json.loads(request.data) == {'video': '日本語.mp4'}


def test_api_errors_show_safe_backend_detail(monkeypatch, tmp_path):
    backend = client.Backend(tmp_path)
    backend.base_url = 'http://127.0.0.1:1234'
    def reject(request, timeout):
        raise HTTPError(request.full_url, 409, 'conflict', {}, BytesIO(b'{"detail":"Output exists"}'))
    monkeypatch.setattr(client, 'urlopen', reject)
    with pytest.raises(client.ServiceError, match='Output exists'):
        backend.request('POST', '/api/file-dubbing', {})


def test_backend_real_start_and_graceful_stop(monkeypatch, tmp_path):
    monkeypatch.setenv('TRANSIROYT_API_PYTHON', sys.executable)
    backend = client.Backend(ROOT, tmp_path / 'data')
    try:
        backend.start(timeout=30)
        process = backend.process
        assert backend.base_url.startswith('http://127.0.0.1:')
        assert backend.request('GET', '/api/file-dubbing')['job'] is None
        assert backend.library()['entries'] == []
        assert backend.request('GET', '/api/task-routing')['language']['chain']
        ready = Path(backend.ready_directory.name)
    finally:
        backend.close()
    assert process.poll() == 0
    assert not ready.exists()
    assert (tmp_path / 'data/token').is_file()


@pytest.mark.parametrize('entered,delete,expected', [('', False, None), ('replacement', False, 'replacement'), ('replacement', True, ''), ('', True, '')])
def test_api_key_blank_preserves_and_explicit_delete_wins(monkeypatch, entered, delete, expected):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(ROOT))
    from windows.desktop import SettingsDialog
    preset = {'id': '1' * 32, 'name': 'Saved API'}
    dialog = SimpleNamespace(
        selected_preset=0, config={'presets': [preset]},
        fields={'api_key': SimpleNamespace(get=lambda: entered)},
        delete_key=SimpleNamespace(get=lambda: delete), refresh=lambda: None,
        preset_list=SimpleNamespace(selection_set=lambda _: None))
    SettingsDialog.apply_preset(dialog)
    assert preset.get('api_key') == expected
    assert ('api_key' in preset) is (expected is not None)
