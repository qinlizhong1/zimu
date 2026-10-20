# -*- coding: utf-8 -*-
"""真实子进程冒烟：video_translator 包必须可在任意 cwd 导入（editable 安装钉子）。

编排层步骤②的 cwd 是任务目录而非包目录——本测试防止"包未安装只靠 cwd
碰巧能跑"的回归（2026-10-21 步骤② ModuleNotFoundError 的教训）。
"""
import subprocess
import sys
from pathlib import Path


def test_video_translator_importable_from_any_cwd(tmp_path):
    r = subprocess.run(
        [sys.executable, "-c", "from video_translator.app.main import main_cli"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"任意 cwd 导入失败: {r.stderr.strip()}"


def test_v2_cli_help_from_data_dir_cwd(tmp_path):
    # 步骤②真实调用形态：任务目录为 cwd 跑 -m ... --help
    r = subprocess.run(
        [sys.executable, "-m", "video_translator.app.main", "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr.strip()
    assert "compose-only" in (r.stdout + r.stderr)
