"""Windows preview inputs must preserve the product distribution boundaries."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("build_windows", Path(__file__).parents[1] / "scripts/build_windows.py")
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def tool_inputs(tmp_path):
    for name in ("ffmpeg.exe", "ffprobe.exe", "node.exe", "llama-server.exe"):
        (tmp_path / name).touch()
    (tmp_path / "licenses").mkdir()
    (tmp_path / "REBUILDING.md").write_text("Source and rebuild instructions")
    return tmp_path


@pytest.mark.parametrize("flag", ["--enable-gpl", "--enable-nonfree"])
def test_reject_incompatible_ffmpeg(tmp_path, monkeypatch, flag):
    tools = tool_inputs(tmp_path)
    monkeypatch.setattr(builder.subprocess, "check_output", lambda *a, **kw: flag)
    with pytest.raises(ValueError, match="GPL"):
        builder.validate_tools(tools)


def test_require_native_notices(tmp_path, monkeypatch):
    tools = tool_inputs(tmp_path)
    (tools / "REBUILDING.md").unlink()
    monkeypatch.setattr(builder.subprocess, "check_output", lambda *a, **kw: "--disable-gpl")
    with pytest.raises(ValueError, match="REBUILDING"):
        builder.validate_tools(tools)


@pytest.mark.skipif(not (Path(__file__).parents[1] / "scripts/export_public.py").exists(),
                    reason="Public snapshots do not include the development exporter")
def test_public_export_contains_windows_runtime_sources():
    spec = importlib.util.spec_from_file_location("export_public", Path(__file__).parents[1] / "scripts/export_public.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    for name in ("windows/desktop.py", "scripts/build_windows.py", "scripts/prepare_windows_irodori.py",
                 "scripts/verify_windows_runtime.py", "requirements-windows-workers.txt", "docs/windows.md"):
        assert exporter.public_path(name) == name
    assert exporter.public_path("windows/token") is None
    assert exporter.public_path("windows/__pycache__/desktop.pyc") is None
