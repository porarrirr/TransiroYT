"""OS credential stores; JSON files contain only opaque item IDs."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
import threading
from contextlib import contextmanager
from functools import wraps

_SETTINGS_LOCK = threading.RLock()


def serialized(action):
    @wraps(action)
    def call(*args, **kwargs):
        # The API moves blocking Keychain operations into worker threads.
        # Keep JSON migration and replacement serialized within this backend.
        with _SETTINGS_LOCK:
            return action(*args, **kwargs)
    return call


class CredentialError(RuntimeError):
    pass


class Keychain:
    def __new__(cls, data):
        if sys.platform == "win32":
            return WindowsCredentials(data)
        return super().__new__(cls)

    def __init__(self, data):
        self.service = 'com.porarri.transiroyt.api.' + hashlib.sha256(str(data.resolve()).encode()).hexdigest()[:24]
        self.cf = ctypes.CDLL('/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation')
        self.sec = ctypes.CDLL('/System/Library/Frameworks/Security.framework/Security')
        pointer = ctypes.c_void_p
        self.cf.CFStringCreateWithCString.argtypes = [pointer, ctypes.c_char_p, ctypes.c_uint32]
        self.cf.CFStringCreateWithCString.restype = pointer
        self.cf.CFDataCreate.argtypes = [pointer, ctypes.c_char_p, ctypes.c_long]
        self.cf.CFDataCreate.restype = pointer
        self.cf.CFDataGetLength.argtypes = [pointer]
        self.cf.CFDataGetLength.restype = ctypes.c_long
        self.cf.CFDataGetBytePtr.argtypes = [pointer]
        self.cf.CFDataGetBytePtr.restype = pointer
        self.cf.CFDictionaryCreateMutable.argtypes = [pointer, ctypes.c_long, pointer, pointer]
        self.cf.CFDictionaryCreateMutable.restype = pointer
        self.cf.CFDictionarySetValue.argtypes = [pointer, pointer, pointer]
        self.cf.CFRelease.argtypes = [pointer]
        self.sec.SecItemCopyMatching.argtypes = [pointer, ctypes.POINTER(pointer)]
        self.sec.SecItemCopyMatching.restype = ctypes.c_int32
        self.sec.SecItemAdd.argtypes = [pointer, pointer]
        self.sec.SecItemAdd.restype = ctypes.c_int32
        self.sec.SecItemDelete.argtypes = [pointer]
        self.sec.SecItemDelete.restype = ctypes.c_int32

    @contextmanager
    def query(self, account, *, value=None, returning=False):
        # The dictionary has no retain callbacks. Own its values until the
        # synchronous Security call completes, then release each exactly once.
        owned = []
        query = self.cf.CFDictionaryCreateMutable(None, 0, None, None)
        def constant(name):
            return ctypes.c_void_p.in_dll(self.sec, name).value
        def string(text):
            result = self.cf.CFStringCreateWithCString(None, text.encode(), 0x08000100)
            owned.append(result)
            return result
        def add(key, item):
            self.cf.CFDictionarySetValue(query, constant(key), item)
        try:
            add('kSecClass', constant('kSecClassGenericPassword'))
            add('kSecAttrService', string(self.service))
            add('kSecAttrAccount', string(account))
            if value is not None:
                encoded = value.encode()
                blob = self.cf.CFDataCreate(None, encoded, len(encoded))
                owned.append(blob)
                add('kSecValueData', blob)
                add('kSecAttrLabel', string('TransiroYT APIキー'))
            if returning:
                add('kSecReturnData', ctypes.c_void_p.in_dll(self.cf, 'kCFBooleanTrue').value)
                add('kSecMatchLimit', constant('kSecMatchLimitOne'))
            yield query
        finally:
            self.cf.CFRelease(query)
            for item in reversed(owned):
                self.cf.CFRelease(item)

    @staticmethod
    def check(status):
        if status:
            raise CredentialError(f'キーチェーンにアクセスできません（OSStatus {status}）。Macのロックを解除し、キーチェーンへのアクセスを許可してから再試行してください。')

    def get(self, account):
        result = ctypes.c_void_p()
        with self.query(account, returning=True) as query:
            status = self.sec.SecItemCopyMatching(query, ctypes.byref(result))
        if status == -25300:
            return None
        self.check(status)
        try:
            return ctypes.string_at(self.cf.CFDataGetBytePtr(result), self.cf.CFDataGetLength(result)).decode()
        finally:
            self.cf.CFRelease(result)

    def put(self, account, value):
        # Callers allocate a new random account, so updating settings never
        # overwrites the credential referenced by the last committed JSON file.
        with self.query(account, value=value) as query:
            self.check(self.sec.SecItemAdd(query, None))
        if self.get(account) != value:
            raise CredentialError('キーチェーンへの保存を確認できません。設定ファイルは変更していません。')

    def delete(self, account):
        with self.query(account) as query:
            status = self.sec.SecItemDelete(query)
        if status != -25300:
            self.check(status)


def write_private_json(path, payload):
    temporary = path.with_suffix('.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as output:
        if sys.platform != "win32":
            os.fchmod(output.fileno(), 0o600)
        json.dump(payload, output, ensure_ascii=False, indent=2)
    temporary.replace(path)


class _WindowsCredential(ctypes.Structure):
    # CREDENTIALW uses DWORD even on 64-bit Windows; c_ulong is 64-bit on Unix.
    _fields_ = [
        ("Flags", ctypes.c_uint32), ("Type", ctypes.c_uint32),
        ("TargetName", ctypes.c_wchar_p), ("Comment", ctypes.c_wchar_p),
        ("LastWritten", ctypes.c_uint64), ("CredentialBlobSize", ctypes.c_uint32),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)), ("Persist", ctypes.c_uint32),
        ("AttributeCount", ctypes.c_uint32), ("Attributes", ctypes.c_void_p),
        ("TargetAlias", ctypes.c_wchar_p), ("UserName", ctypes.c_wchar_p),
    ]


class WindowsCredentials:
    """Generic credentials protected by the current Windows user's vault."""
    def __init__(self, data):
        self.service = 'com.porarri.transiroyt.api.' + hashlib.sha256(str(data.resolve()).encode()).hexdigest()[:24]
        self.api = ctypes.WinDLL('Advapi32.dll', use_last_error=True)
        pointer = ctypes.POINTER(_WindowsCredential)
        self.api.CredReadW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                                       ctypes.POINTER(pointer)]
        self.api.CredReadW.restype = ctypes.c_int
        self.api.CredWriteW.argtypes = [pointer, ctypes.c_uint32]
        self.api.CredWriteW.restype = ctypes.c_int
        self.api.CredDeleteW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32]
        self.api.CredDeleteW.restype = ctypes.c_int
        self.api.CredFree.argtypes = [ctypes.c_void_p]
        self.api.CredFree.restype = None

    def target(self, account):
        return f'{self.service}/{account}'

    @staticmethod
    def check(success, *, missing=False):
        if success:
            return True
        error = ctypes.get_last_error()
        if missing and error == 1168:  # ERROR_NOT_FOUND
            return False
        raise CredentialError(f'Windows資格情報マネージャーにアクセスできません（エラー {error}）。')

    def get(self, account):
        result = ctypes.POINTER(_WindowsCredential)()
        if not self.check(self.api.CredReadW(self.target(account), 1, 0, ctypes.byref(result)), missing=True):
            return None
        try:
            return ctypes.string_at(result.contents.CredentialBlob,
                                    result.contents.CredentialBlobSize).decode('utf-8')
        finally:
            self.api.CredFree(result)

    def put(self, account, value):
        encoded = value.encode('utf-8')
        if len(encoded) > 2560:  # CRED_MAX_CREDENTIAL_BLOB_SIZE
            raise CredentialError('APIキーがWindows資格情報の保存上限を超えています。')
        blob = (ctypes.c_ubyte * len(encoded)).from_buffer_copy(encoded)
        credential = _WindowsCredential(Type=1, TargetName=self.target(account),
                                        CredentialBlobSize=len(encoded), CredentialBlob=blob,
                                        Persist=2, UserName='TransiroYT')
        self.check(self.api.CredWriteW(ctypes.byref(credential), 0))
        if self.get(account) != value:
            raise CredentialError('Windows資格情報への保存を確認できません。設定ファイルは変更していません。')

    def delete(self, account):
        self.check(self.api.CredDeleteW(self.target(account), 1, 0), missing=True)
