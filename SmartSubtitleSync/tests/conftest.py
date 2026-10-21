# -*- coding: utf-8 -*-
"""共享测试助手：合成媒体对（say TTS + ffmpeg）与任务执行器。"""
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _hermetic_user_config(tmp_path, monkeypatch):
    """测试套件不读真机 ~/.SmartSubtitleSync/config.json（用户设置只影响生产行为）。"""
    monkeypatch.setattr("app.utils.config.USER_CONFIG_PATH",
                        tmp_path / "no_user_config.json")


def synth_chinese_wav(tmp_path: Path, text: str, voice: str = "Tingting") -> Path:
    aiff = tmp_path / "tts.aiff"
    wav = tmp_path / "tts.wav"
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text],
                   check=True, capture_output=True, timeout=120)
    subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ac", "1", "-ar", "16000",
                    str(wav)], check=True, capture_output=True)
    return wav


def generate_synth_pair(tmp_path: Path, text: str) -> tuple[Path, Path]:
    """生成 讲稿 + 合成语音视频 对（spec §14.2 合成样本）。"""
    wav = synth_chinese_wav(tmp_path, text)
    video = tmp_path / "sample.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav),
         "-f", "lavfi", "-i", "color=black:s=640x360:r=10",
         "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)],
        check=True, capture_output=True)
    script = tmp_path / "script.txt"
    script.write_text(text, encoding="utf-8")
    return video, script


def run_task(video: Path, script: Path, out_dir: Path, cfg=None):
    """端到端执行器：TaskManager 全管线。"""
    from app.core.task_manager import TaskInputs, TaskManager
    from app.utils.config import AppConfig, load_config

    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = TaskInputs(video=Path(video), script=Path(script),
                        output_dir=out_dir, cfg=cfg or load_config())
    return TaskManager(inputs).run()
