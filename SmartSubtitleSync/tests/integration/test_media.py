# -*- coding: utf-8 -*-
import subprocess

import pytest

from app.core.audio_extractor import TempWorkspace, extract_wav
from app.core.media_probe import check_audio_video, probe


def _make_video(path, audio="sine=frequency=440:duration=5", dur=5):
    subprocess.run(
        ["ffmpeg", "-y",
         "-f", "lavfi", "-i", f"testsrc2=s=320x240:d={dur}:r=30",
         "-f", "lavfi", "-i", audio,
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
         "-shortest", str(path)],
        check=True, capture_output=True)


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    v = d / "测试 视频 [特殊].mp4"  # 中文+空格+方括号路径
    _make_video(v)
    return v


@pytest.fixture(scope="session")
def no_audio_video(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    v = d / "no_audio.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:d=4:r=30",
         "-c:v", "libx264", "-preset", "ultrafast", str(v)],
        check=True, capture_output=True)
    return v


def test_probe_reads_streams(sample_video):
    info = probe(sample_video)
    assert abs(info.container_duration - 5.0) < 0.5
    assert (info.width, info.height) == (320, 240)
    assert abs(info.fps - 30.0) < 1.0
    assert info.audio_streams == 1
    assert abs(info.audio_duration - 5.0) < 0.5


def test_probe_missing_file_raises():
    from pathlib import Path
    with pytest.raises(FileNotFoundError):
        probe(Path("/nonexistent/video.mp4"))


def test_chinese_space_path_extraction(sample_video, tmp_path):  # Review Focus #2
    out = tmp_path / "out.wav"
    extract_wav(sample_video, out)
    import soundfile as sf
    wav, sr = sf.read(str(out), dtype="float32")
    assert sr == 16000
    assert len(wav) / sr > 4.0  # ≈5s


def test_no_audio_stream_is_hard_error(no_audio_video):
    info = probe(no_audio_video)
    issues = check_audio_video(info)
    assert any(i.severity == "error" for i in issues)


def test_legal_duration_mismatch_is_warning_only(tmp_path):
    # 视频流比音频流长 1.5s（片尾黑屏常见）→ 警告，不是错误
    v = tmp_path / "tail.mp4"
    subprocess.run(
        ["ffmpeg", "-y",
         "-f", "lavfi", "-i", "testsrc2=s=320x240:d=6:r=30",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=4.5",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
         str(v)],
        check=True, capture_output=True)
    info = probe(v)
    issues = check_audio_video(info)
    errs = [i for i in issues if i.severity == "error"]
    warns = [i for i in issues if i.severity == "warning"]
    assert not errs, errs
    assert warns, "音视频时长差异应产生警告"


def test_workspace_cleans_on_exception(tmp_path):
    base = tmp_path / "ws"
    with pytest.raises(RuntimeError):
        with TempWorkspace(base):
            (base / "temp.wav").write_bytes(b"\0" * 100)
            raise RuntimeError("boom")
    assert not base.exists() or not any(base.rglob("temp.wav"))
    # 正常退出也清理
    with TempWorkspace(base):
        (base / "junk.bin").write_text("y")
    assert not any(base.rglob("junk.bin"))


def test_workspace_keep_list_survives(tmp_path):
    base = tmp_path / "ws2"
    with TempWorkspace(base, keep=("report.json",)) as ws:
        (ws / "report.json").write_text("{}")
        (ws / "temp.wav").write_bytes(b"\0" * 100)
    assert (base / "report.json").exists()
    assert not (base / "temp.wav").exists()
