# -*- coding: utf-8 -*-
"""步骤①② 进度条数据源：v2 stdout 行 → 进度分数（阶段标记+下载百分比，单调）。"""
import pytest

from app.core.workflow.v2_progress import StdoutProgressTracker


def test_stage_markers_map_to_intervals():
    t = StdoutProgressTracker()
    assert t.feed("Step 1/6: Extracting audio...") is None  # 0% 不重复上报
    assert t.feed("  → audio.wav ready") is None          # 普通行无进度
    assert t.feed("Step 2/6: Transcribing...") == pytest.approx(1 / 6)
    assert t.feed("Step 6/6: Composing...") == pytest.approx(5 / 6)
    assert t.finish() == 1.0


def test_download_percentage_within_first_stage():
    t = StdoutProgressTracker()
    # yt-dlp 下载发生在 Step 1/6 之前 → 占第一区间 [0, 1/6)
    assert t.feed("[download]  50.0% of ~10.00MiB") == pytest.approx(0.5 / 6)
    assert t.feed("[download] 100.0% of ~10.00MiB") == pytest.approx(1 / 6)
    # Step 1/6 起点不回退（仍为 1/6 → 无新值）
    assert t.feed("Step 1/6: Extracting audio...") is None


def test_custom_download_line_within_first_stage():
    """download_service 的自定义下载行（整行、无 [download] 前缀）也要能驱动进度。"""
    t = StdoutProgressTracker()
    assert t.feed("  ⬇ Downloading... 45%") == pytest.approx(0.45 / 6)
    assert t.feed("  ⬇ Downloading... 100%") == pytest.approx(1 / 6)


def test_monotonic_never_regresses():
    t = StdoutProgressTracker()
    assert t.feed("Step 3/6: ...") == pytest.approx(2 / 6)
    assert t.feed("Step 2/6: ...") is None                # 乱序/回退行不上报
    assert t.feed("[download] 99%") is None               # 低于当前值
    assert t.finish() == 1.0


def test_finish_always_reaches_one():
    t = StdoutProgressTracker()
    assert t.finish() == 1.0                              # 无任何阶段行也能收尾


def test_tts_per_segment_subdivides_stage():
    t = StdoutProgressTracker()
    t.feed("Step 2/6: Synthesizing speech...")
    # 阶段区间 [1/6, 2/6)：Phase 1（TTS）占前半，Phase 2（TTS2）占后半
    assert t.feed("TTS 1/4") == pytest.approx(1 / 6 + 0.125 / 6)
    assert t.feed("TTS 4/4") == pytest.approx(1 / 6 + 0.5 / 6)
    assert t.feed("TTS2 1/3") == pytest.approx(1 / 6 + (0.5 + 1 / 6) / 6)
    assert t.feed("TTS2 3/3") == pytest.approx(2 / 6)


def test_compose_only_stage_markers():
    """步骤②：Step 1/3（TTS，内含逐段行）→ Step 2/3（合成）→ finish=1.0。"""
    t = StdoutProgressTracker()
    assert t.feed("Step 1/3: Synthesizing TTS (21/21 changed)...") is None  # 0 起点不重报
    assert t.feed("TTS 10/21") == pytest.approx(10 / 21 * 0.5 / 3)  # Phase 1 占区间前半
    assert t.feed("Step 2/3: Composing final video...") == pytest.approx(1 / 3)
    assert t.finish() == 1.0


class TestCancelWhileSilent:
    """取消响应不依赖 v2 日志节奏（1431：静默期点取消按钮一直灰）。"""

    def test_cancel_during_silence_within_one_second(self):
        import io
        import threading
        import time
        import unittest.mock as mock
        from pathlib import Path
        from app.core.workflow.v2_runner import WorkflowError, _run_v2
        import app.core.workflow.v2_runner as vr

        def fake_popen(*a, **kw):
            return type("P", (), {
                "stdout": io.StringIO(""),   # 立即 EOF：pump 线程马上退出
                "stderr": io.StringIO(""),
                "terminate": lambda self: None,
                "kill": lambda self: None,
                "poll": lambda self: None,   # 永远"存活"=模拟吊死的 v2
                "wait": lambda self, timeout=None: 0,
                "returncode": 0,
            })()

        cancel = threading.Event()
        outcome = {}

        def target():
            try:
                _run_v2(["x"], Path("."), cancel)
            except WorkflowError as ex:
                outcome["msg"] = str(ex)
            except Exception as ex:  # noqa: BLE001
                outcome["err"] = f"{type(ex).__name__}: {ex}"

        with mock.patch.object(vr.subprocess, "Popen", fake_popen):
            th = threading.Thread(target=target, daemon=True)
            th.start()
            th.join(1.0)               # 进入静默轮询期
            t0 = time.time()
            cancel.set()               # 静默期点取消
            th.join(timeout=5)
        assert outcome.get("msg") == "已取消"
        assert time.time() - t0 < 2, "取消应在 1 秒内生效"
