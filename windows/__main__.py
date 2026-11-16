"""Windowed Python has no console, so report startup failures explicitly."""
import sys
import traceback

from .client import data_directory
from .desktop import main

try:
    main()
except Exception:
    data = data_directory()
    data.mkdir(parents=True, exist_ok=True)
    log = data / 'windows-desktop.log'
    log.write_text(traceback.format_exc(), encoding='utf-8')
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f'TransiroYTを起動できませんでした。\nログ: {log}', 'TransiroYT', 0x10)
    else:
        traceback.print_exc()
    raise SystemExit(1) from None
