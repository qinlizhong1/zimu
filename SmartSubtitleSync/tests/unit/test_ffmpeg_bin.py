# -*- coding: utf-8 -*-
"""ffmpeg/ffprobe 解析：PATH 优先（零行为变化），PATH 缺失时配置兜底。"""
from pathlib import Path
from types import SimpleNamespace

import app.utils.ffmpeg as fb


def _mk_fake(path: Path) -> Path:
    path.write_text("")
    path.chmod(0o755)
    return path


def test_path_present_returns_bare_name(tmp_path, monkeypatch):
    """PATH 里有 ffmpeg → 维持裸名（含测试注入场景），配置不抢优先级。"""
    fake = _mk_fake(tmp_path / "pathffmpeg")
    monkeypatch.setattr(fb.shutil, "which",
                        lambda n: str(fake) if n == "ffmpeg" else None)
    monkeypatch.setattr(fb, "_configured_bin",
                        lambda: str(tmp_path / "cfgffmpeg"))
    assert fb.ffmpeg_bin() == "ffmpeg"


def test_path_missing_uses_config(tmp_path, monkeypatch):
    """GUI 从 Finder 启动等 PATH 缺失场景：用配置 ffmpeg.bin 兜底。"""
    cfg_ff = _mk_fake(tmp_path / "cfgffmpeg")
    monkeypatch.setattr(fb.shutil, "which", lambda n: None)
    monkeypatch.setattr(fb, "_configured_bin", lambda: str(cfg_ff))
    assert fb.ffmpeg_bin() == str(cfg_ff)


def test_path_missing_no_config_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(fb.shutil, "which", lambda n: None)
    monkeypatch.setattr(fb, "_configured_bin", lambda: "")
    assert fb.ffmpeg_bin() == "ffmpeg"


def test_ffprobe_derives_sibling(tmp_path, monkeypatch):
    cfg_ff = _mk_fake(tmp_path / "ffmpeg")       # 配置指向 bin/ffmpeg
    cfg_probe = _mk_fake(tmp_path / "ffprobe")   # 同目录 ffprobe 兜底
    monkeypatch.setattr(fb.shutil, "which", lambda n: None)
    monkeypatch.setattr(fb, "_configured_bin", lambda: str(cfg_ff))
    assert fb.ffprobe_bin() == str(cfg_probe)


def test_slice_uses_ffmpeg_bin(tmp_path, monkeypatch):
    """dub_alignment 的窗口切片命令必须走 ffmpeg_bin（PATH 缺失也能找到）。"""
    from app.core.workflow import dub_alignment as da
    from app.core.workflow.window_bridge import WindowSegment

    cfg_ff = _mk_fake(tmp_path / "cfgffmpeg")
    monkeypatch.setattr(fb.shutil, "which", lambda n: None)
    monkeypatch.setattr(fb, "_configured_bin", lambda: str(cfg_ff))

    provider = da.SpanProvider(video=tmp_path / "v.mp4", tmp_base=tmp_path)
    provider._tmp = tmp_path
    provider._whole_wav = tmp_path / "whole.wav"
    captured = {}

    class _R:
        returncode = 0
        stderr = ""

    monkeypatch.setattr(
        da.subprocess, "run",
        lambda cmd, **kw: (captured.update(cmd0=cmd[0]), _R())[1])
    provider._slice_default(WindowSegment(3, 1.0, 2.0, "x"))
    assert captured["cmd0"] == str(cfg_ff)
