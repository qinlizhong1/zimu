# -*- coding: utf-8 -*-
"""Task 24：合成音频全管线端到端（spec §14.2：合成数据不能证明真实语音精度）。"""
import json
import subprocess

import pytest

from tests.conftest import generate_synth_pair, run_task

TEXT = "大家好，今天介绍计算机缓存。缓存是高速数据存储层。"


def _tts_available(tmp) -> bool:
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        try:
            subprocess.run(["say", "-v", "Tingting",
                            "-o", str(Path(td) / "p.aiff"), "测"],
                           check=True, capture_output=True, timeout=30)
            return True
        except Exception:
            return False


@pytest.mark.integration
@pytest.mark.model
@pytest.mark.slow
def test_full_pipeline_synthetic(tmp_path):
    if not _tts_available(tmp_path):
        pytest.skip("系统无中文 TTS 语音（say/Tingting），合成端到端不可用")
    from app.core.media_probe import probe
    from app.core.subtitle_writer import parse_srt
    from app.core.video_renderer import check_env

    video, script = generate_synth_pair(tmp_path, TEXT)
    out = tmp_path / "out"
    result = run_task(video, script, out)
    env = check_env()
    dur = probe(video).container_duration

    srt_files = list(out.glob("*.srt"))
    report_files = list(out.glob("*_alignment_report.json"))

    if env.ok:
        assert result.ok, result.message
        assert list(out.glob("*_subtitled.mp4")), "应有烧录产物"
    else:
        # 本机缺 libass：管线在 burn 阶段如实失败，SRT/报告保留（spec §11）
        assert not result.ok and result.stage.value == "failed"
        assert "burn" in result.message
        assert result.outputs["srt"].exists()
        assert result.outputs["report"].exists()

    cues = parse_srt(srt_files[0])
    assert cues
    assert cues[0].start >= 0
    assert cues[-1].end <= dur + 0.5
    report = json.loads(report_files[0].read_text(encoding="utf-8"))
    assert report["calibration"]["mms"] in ("uncalibrated", "synthetic_calibrated")
    assert report["data_origin"] == "synthetic"
    assert report["engine"]
    # 任务目录与状态文件
    state = json.loads((result.outputs["task_dir"] / "state.json").read_text())
    assert "srt" in state["stages_done"]
