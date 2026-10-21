# -*- coding: utf-8 -*-
"""Task 19：烧录自检 + 合成 + 输出验证（需 ffmpeg；模型不需要）。"""
import subprocess
import threading

import pytest

from app.core.media_probe import probe
from app.core.video_renderer import (BurnStyle, _unique_output,
                                     check_env, escape_filter_path,
                                     verify_output)

SRT_TEXT = "1\n00:00:00,000 --> 00:00:02,000\n大家好字幕测试\n\n" \
           "2\n00:00:02,200 --> 00:00:03,000\n第二行内容\n"


@pytest.fixture(scope="module")
def env():
    return check_env()


def make_video(path, seconds, size="320x240", rate=10):
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi",
         "-i", f"testsrc=duration={seconds}:size={size}:rate={rate}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True)
    return path


def test_escape_filter_path_roundtrip():
    p = "a:b'c.srt"
    esc = escape_filter_path(p)
    inner = esc[1:-1]
    assert inner == "a\\:b\\'c.srt"  # ':' 与 "'" 均转义
    back = inner.replace("\\'", "'").replace("\\:", ":").replace("\\\\", "\\")
    assert back == p


def test_check_env_items_and_guidance(env):
    names = {i.name for i in env.items}
    assert {"ffmpeg", "ffprobe", "subtitles_filter", "font",
            "smoke_burn", "force_style"} <= names
    for it in env.items:
        if not it.ok:
            assert it.guidance, f"失败项 {it.name} 必须附修复指引"
            assert it.detail


def test_burn_progress_and_output(tmp_path, env):
    if not env.ok:
        pytest.skip(f"烧录环境不完整: {[i.name for i in env.items if not i.ok]}")
    from app.core.video_renderer import burn

    video = make_video(tmp_path / "v.mp4", 3)
    srt = tmp_path / "v.srt"
    srt.write_text(SRT_TEXT, encoding="utf-8")
    seen = []
    out = burn(video, srt, tmp_path / "out.mp4", BurnStyle(),
               progress=seen.append)
    assert out.exists() and out != video
    assert seen == sorted(seen), "进度必须单调"
    assert seen and seen[-1] >= 0.9
    issues = [i for i in verify_output(out, probe(video))
              if i.severity == "error"]
    assert issues == []


def test_burn_error_propagates_when_env_broken(tmp_path, env):
    # 无 libass 环境：烧录失败必须以可读 RuntimeError 冒出（不静默）
    if env.ok:
        pytest.skip("环境正常时该路径由 test_burn_progress_and_output 覆盖")
    from app.core.video_renderer import burn

    video = make_video(tmp_path / "v.mp4", 1)
    srt = tmp_path / "v.srt"
    srt.write_text(SRT_TEXT, encoding="utf-8")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        burn(video, srt, tmp_path / "out.mp4", BurnStyle())


def test_burn_cancel_before_start(tmp_path, env):
    from app.core.errors import OperationCancelled
    from app.core.video_renderer import burn

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(OperationCancelled):
        burn(tmp_path / "nope.mp4", tmp_path / "nope.srt",
             tmp_path / "out.mp4", BurnStyle(), cancel=cancel)


def test_verify_output_dual_threshold(tmp_path):
    src = make_video(tmp_path / "src.mp4", 6)
    ok_out = make_video(tmp_path / "ok.mp4", 6.5)    # 差 0.5s → 通过
    bad_out = make_video(tmp_path / "bad.mp4", 9.0)  # 差 3s → 错误
    src_info = probe(src)
    assert [i for i in verify_output(ok_out, src_info)
            if i.severity == "error"] == []
    errs = [i for i in verify_output(bad_out, src_info)
            if i.severity == "error"]
    assert any(i.code == "DURATION_MISMATCH" for i in errs)


def test_verify_output_resolution_mismatch(tmp_path):
    src = make_video(tmp_path / "s.mp4", 3, size="320x240")
    other = make_video(tmp_path / "o.mp4", 3, size="640x480")
    errs = [i for i in verify_output(other, probe(src))
            if i.severity == "error"]
    assert any(i.code == "RESOLUTION_MISMATCH" for i in errs)


def test_unique_output_suffix(tmp_path):
    p = tmp_path / "o.mp4"
    p.touch()
    p2 = _unique_output(p)
    assert p2 != p and p2.exists() is False
    p2.touch()
    p3 = _unique_output(p)
    assert p3 != p and p3 != p2


def test_libass_warning_detection():
    # 成功的字体选择日志（-> 命中字体文件）不是错误；真失败才算
    from app.core.video_renderer import _libass_error_line

    ok_line = ("[Parsed_subtitles_0 @ 0x81] fontselect: (Hiragino Sans GB, 400, 0)"
               " -> /System/Library/Fonts/Hiragino Sans GB.ttc, -1, HiraginoSansGB-W3")
    assert _libass_error_line("") == ""
    assert _libass_error_line(ok_line) == ""
    bad = "fontselect: failed to find any fallback"
    assert bad in _libass_error_line(bad)
    assert _libass_error_line("libass: error occurred") != ""


def test_progress_line_handles_na():
    # ffmpeg -progress 首帧前会发 out_time_us=N/A，不得让 int() 崩
    from app.core.video_renderer import _progress_frac

    assert _progress_frac("out_time_us=N/A", 85.2) is None
    assert _progress_frac("out_time_ms=N/A", 85.2) is None
    assert _progress_frac("out_time_us=12345678", 85.2) == pytest.approx(
        12.345678 / 85.2)
    assert _progress_frac("out_time_us=999999999999", 10.0) == 1.0  # 封顶
    assert _progress_frac("out_time_us=100", 0.0) is None           # 无时长


def test_force_style_resolution_aware():
    # 字号锚定短边：单字高 = min(W,H) × 占比；ASS FontSize 按 PlayResY=288 换算
    from app.core.video_renderer import BurnStyle

    st = BurnStyle(font_width_ratio=0.05)
    # 竖屏 1080x1920：短边 1080 → 54px → FontSize = 54*288/1920 = 8.1 → 8
    assert "FontSize=8" in st.force_style(1080, 1920)
    # 横屏 1920x1080：短边 1080 → 54px（不再是宽锚定的 96px）→ 54*288/1080 = 14.4 → 14
    assert "FontSize=14" in st.force_style(1920, 1080)
    # 超大比例（冒烟测试用）：320x240 短边 240 → 120px → FontSize = 120*288/240 = 144
    big = BurnStyle(font_width_ratio=0.5)
    assert "FontSize=144" in big.force_style(320, 240)
