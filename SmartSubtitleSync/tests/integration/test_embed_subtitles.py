# -*- coding: utf-8 -*-
"""Task 5：步骤③ embed_subtitles（真实烧录）。"""
import json
import shutil
import subprocess

import pytest

from app.core.subtitle_writer import parse_srt
from app.core.workflow.embed import run_embed
from app.core.workflow.v2_runner import WorkflowError


def make_video(path, seconds=6):
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi",
         "-i", f"testsrc=duration={seconds}:size=320x240:rate=10",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(path)],
        check=True, capture_output=True)
    return path


def make_task(tmp_path, with_json=True, with_video=True):
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    if with_video:
        make_video(out / "demo_zh.mp4")
    if with_json:
        (out / "demo_zh.json").write_text(json.dumps([
            {"index": 1, "start": 0.0, "end": 3.0, "text": "hello cache",
             "translation": "大家好，今天介绍计算机缓存。", "tts_duration": 2.9},
            {"index": 2, "start": 3.2, "end": 5.8, "text": "bye cache",
             "translation": "缓存能显著提升读取速度。", "tts_duration": 2.5},
        ], ensure_ascii=False), encoding="utf-8")
    return task


@pytest.fixture(autouse=True)
def _deterministic_embed(monkeypatch):
    """集成测试用合成正弦音频：配音对齐无语义、发布物料需真实 LLM——
    两者关闭以保持确定性（路径由 tests/unit/ 覆盖）。"""
    import app.core.workflow.embed as emb
    real_load = emb.load_config

    def patched(path=None):
        cfg = real_load(path)
        cfg.workflow["embed_forced_alignment"] = False
        cfg.workflow["publish_materials"] = False
        return cfg

    monkeypatch.setattr(emb, "load_config", patched)


@pytest.mark.integration
def test_run_embed_full(tmp_path):
    task = make_task(tmp_path)
    seen = []
    result = run_embed(task, progress=seen.append)
    subs = task / "subs"
    assert result["srt"] == subs / "demo_final.srt"       # srt/报告仍在 subs/
    assert result["report"].name == "demo_final_report.json"
    assert result["video"] == task / "demo_final.mp4"      # mp4 在任务根（与 output 同层）
    assert result["video"].exists()
    cues = parse_srt(result["srt"])
    assert len(cues) >= 2
    assert cues[0].start == pytest.approx(0.0)
    assert cues[-1].end <= 6.0
    assert all("缓存" in c.original_text or "大家好" in c.original_text
               or "速度" in c.original_text for c in cues)
    rep = json.loads(result["report"].read_text(encoding="utf-8"))
    assert rep["timing_source"] == "tts_window"
    assert rep["data_origin"] in ("synthetic", "real")
    assert rep["engine"] == "workflow_embed"
    assert result["verify_errors"] == []
    assert seen == sorted(seen)


@pytest.mark.integration
def test_rerun_keeps_single_final_video(tmp_path):
    # 无论执行多少次③：只保留一个 <stem>_final.mp4（删旧，不加 -2 后缀）
    task = make_task(tmp_path)
    run_embed(task)
    run_embed(task)
    finals = list(task.glob("*_final.mp4"))
    assert finals == [task / "demo_final.mp4"]        # 无 -2/-3 副本
    assert not (task / "subs" / "demo_final-2.mp4").exists()


@pytest.mark.integration
def test_rerun_removes_legacy_subs_final(tmp_path):
    # 旧版本产物 subs/<stem>_final.mp4 重跑时一并清除
    task = make_task(tmp_path)
    legacy = task / "subs" / "demo_final.mp4"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_bytes(b"old")
    run_embed(task)
    assert not legacy.exists()
    assert (task / "demo_final.mp4").exists()


def test_run_embed_missing_json_points_to_step2(tmp_path):
    task = make_task(tmp_path, with_json=False)
    with pytest.raises(WorkflowError) as ei:
        run_embed(task)
    assert "步骤②" in str(ei.value) or "_zh.json" in str(ei.value)


def test_run_embed_missing_video_points_to_step2(tmp_path):
    task = make_task(tmp_path, with_video=False)
    with pytest.raises(WorkflowError) as ei:
        run_embed(task)
    assert "步骤②" in str(ei.value) or "_zh.mp4" in str(ei.value)


@pytest.mark.integration
def test_cli_exit_codes(tmp_path):
    task = make_task(tmp_path)
    r = subprocess.run(
        [".venv/bin/python", "scripts/embed_subtitles.py", str(task)],
        capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "demo_final.mp4" in (r.stdout + r.stderr)

    empty = tmp_path / "empty"
    (empty / "output").mkdir(parents=True)
    r2 = subprocess.run(
        [".venv/bin/python", "scripts/embed_subtitles.py", str(empty)],
        capture_output=True, text=True, timeout=60)
    assert r2.returncode == 2
    assert "步骤②" in r2.stderr
