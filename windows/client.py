"""Display-independent desktop service ownership and authenticated API client."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class ServiceError(RuntimeError):
    pass


def data_directory():
    override = os.environ.get('TRANSIROYT_DATA_DIR')
    if override:
        return Path(override).expanduser().resolve()
    local = os.environ.get('LOCALAPPDATA')
    return (Path(local) / 'TransiroYT' if local else Path.home() / 'AppData/Local/TransiroYT').resolve()


def launch_environment(root, data):
    env = dict(os.environ)
    env.update(TRANSIROYT_RESOURCE_ROOT=str(root), TRANSIROYT_DATA_DIR=str(data),
               PYTHONPATH=os.pathsep.join((str(root), str(root / 'backend'))),
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
    env['PATH'] = os.pathsep.join((str(root / 'bin'), env.get('PATH', '')))
    workers = root / 'runtime/workers/python.exe'
    index = root / 'runtime/indextts/python.exe'
    if workers.is_file():
        env.setdefault('TRANSIROYT_TTS_PYTHON', str(workers))
    if index.is_file():
        env.setdefault('TRANSIROYT_INDEXTTS_PYTHON', str(index))
    return env


class Backend:
    def __init__(self, root, data=None):
        self.root = Path(root).resolve()
        self.data = Path(data) if data else data_directory()
        self.process = None
        self.base_url = ''
        self.token = ''
        self.log = None
        self.ready_directory = None
        self.stopping = threading.Event()

    def request(self, method, path, body=None, *, timeout=30):
        headers = {'Authorization': f'Bearer {self.token}'}
        payload = None
        if body is not None:
            payload = json.dumps(body, ensure_ascii=False).encode('utf-8')
            headers['Content-Type'] = 'application/json'
        request = Request(self.base_url + path, data=payload, headers=headers, method=method)
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            try:
                detail = json.load(exc).get('detail', '要求を処理できませんでした。')
            except (ValueError, OSError):
                detail = f'サーバーがHTTP {exc.code}を返しました。'
            raise ServiceError(str(detail)) from None
        except (URLError, TimeoutError, OSError, ValueError):
            raise ServiceError('アプリの処理サーバーに接続できません。ログを確認してください。') from None

    def start(self, *, timeout=60):
        self.data.mkdir(parents=True, exist_ok=True)
        self.ready_directory = tempfile.TemporaryDirectory(prefix='desktop-', dir=self.data)
        ready = Path(self.ready_directory.name) / 'connection.json'
        python = os.environ.get('TRANSIROYT_API_PYTHON')
        bundled = self.root / 'runtime/python/python.exe'
        python = python or (str(bundled) if bundled.is_file() else sys.executable)
        self.log = (self.data / 'windows-backend.log').open('ab')
        options = {'creationflags': subprocess.CREATE_NO_WINDOW} if sys.platform == 'win32' else {}
        self.process = subprocess.Popen(
            [python, '-B', '-m', 'windows.server', '--ready-file', str(ready)],
            cwd=self.root, env=launch_environment(self.root, self.data),
            stdin=subprocess.PIPE, stdout=self.log, stderr=subprocess.STDOUT, **options)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.stopping.is_set():
                self.close()
                raise ServiceError('アプリを終了しています。')
            if self.process.poll() is not None:
                self.close()
                raise ServiceError('処理サーバーが終了しました。ログを確認してください。')
            if ready.is_file():
                try:
                    self.base_url = f'http://127.0.0.1:{json.loads(ready.read_text())["port"]}'
                    self.token = (self.data / 'token').read_text().strip()
                    health = self.request('GET', '/health', timeout=1)
                    expected = hashlib.sha256(str(self.data.resolve()).encode()).hexdigest()
                    if health['service'] == 'transiroyt' and health['data_id'] == expected:
                        return self
                except (OSError, ValueError, KeyError, ServiceError):
                    pass
            time.sleep(0.1)
        self.close()
        raise ServiceError('処理サーバーの起動がタイムアウトしました。ログを確認してください。')

    def library(self, directory=None):
        query = '?' + urlencode({'directory': str(directory)}) if directory else ''
        return self.request('GET', '/api/library' + query)

    def close(self):
        self.stopping.set()
        if self.process:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write(b'q')
                    self.process.stdin.flush()
                    self.process.stdin.close()
                    self.process.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    if sys.platform == 'win32':
                        subprocess.run(['taskkill', '/PID', str(self.process.pid), '/T', '/F'],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       creationflags=subprocess.CREATE_NO_WINDOW, check=False)
                    else:
                        self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None
        if self.log:
            self.log.close()
            self.log = None
        if self.ready_directory:
            self.ready_directory.cleanup()
            self.ready_directory = None
