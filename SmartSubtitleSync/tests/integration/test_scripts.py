# -*- coding: utf-8 -*-
"""Task 26：安装/启动脚本静态与 dry-run 检查。"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTALL = ROOT / "scripts" / "install.sh"
RUN = ROOT / "scripts" / "run.sh"


def test_scripts_exist_and_executable_hint():
    for s in (INSTALL, RUN):
        assert s.exists()
        head = s.read_text(encoding="utf-8").splitlines()[0]
        assert head.startswith("#!/")


def test_bash_syntax():
    for s in (INSTALL, RUN):
        r = subprocess.run(["bash", "-n", str(s)], capture_output=True, text=True)
        assert r.returncode == 0, f"{s.name} 语法错误: {r.stderr}"


def test_install_dry_run_steps():
    r = subprocess.run(["bash", str(INSTALL), "--dry-run"],
                       capture_output=True, text=True, timeout=120)
    out = r.stdout
    combined = out + r.stderr
    assert "FFmpeg" in combined or "subtitles" in combined
    assert "uv" in combined
    if r.returncode == 0:
        # 环境完整：全步骤与模型说明可见
        assert "requirements.txt" in combined
        assert "安装完成" in out
        assert "models_cache" in out
    else:
        # 本机缺 libass：步骤 3 退出码 2 + 修复指引（spec §15 行为）
        assert r.returncode == 2
        assert "brew reinstall ffmpeg" in r.stderr


def test_run_sh_static_contract():
    text = RUN.read_text(encoding="utf-8")
    assert ".venv/bin/python" in text          # venv 检查
    assert "bootstrap.log" in text             # 日志路径提示
    assert "install.sh" in text                # 缺 venv 时给安装指引
    assert "main.py" in text
