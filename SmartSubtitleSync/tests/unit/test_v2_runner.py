# -*- coding: utf-8 -*-
"""Task 3：v2 子进程编排（fake subprocess，不真跑 v2）。"""
import subprocess
import threading
from pathlib import Path

import pytest

from app.core.workflow.v2_runner import (WorkflowError, run_step1, run_step2,
                                         v2_python)


def test_v2_python_missing_env_raises_with_guidance(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", str(tmp_path / "nope.bin"))
    with pytest.raises(WorkflowError) as ei:
        v2_python()
    assert "TRANSFER_VENV_PYTHON" in str(ei.value) or "v2" in str(ei.value)
    assert "指引" in str(ei.value) or "install" in str(ei.value).lower()


def test_v2_python_default_path(monkeypatch):
    monkeypatch.delenv("TRANSFER_VENV_PYTHON", raising=False)
    p = v2_python()
    assert p.endswith((".venv/bin/python", ".venv/bin/python3"))


class FakePopen:
    """记录命令行与终止调用；按脚本返回码。"""
    instances = []

    def __init__(self, cmd, stdout=None, stderr=None, text=False, cwd=None,
                 **kw):
        self.cmd = cmd
        self.cwd = cwd
        self.stdout = stdout
        self.stderr = stderr
        self.terminated = False
        self._rc = 0
        FakePopen.instances.append(self)

    def set_returncode(self, rc):
        self._rc = rc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return True


class _Pipe:
    def __init__(self, lines=()):
        self._lines = list(lines)

    def __iter__(self):
        return iter(self._lines)


def test_run_step1_command_shape(tmp_path, monkeypatch):
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["cwd"] = kw.get("cwd")
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["Step 1/6: ..."])
        proc.stderr = _Pipe([])
        proc.wait = lambda: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    # step1 完成后找 output/ 下 *_zh.mp4
    task = tmp_path / "t"
    (task / "output").mkdir(parents=True)
    (task / "output" / "demo_zh.mp4").write_bytes(b"mp4")
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")

    out = run_step1("https://youtu.be/x", task)
    cmd = " ".join(captured["cmd"])
    assert "-m video_translator.app.main" in cmd
    assert "--subtitle-mode none" in cmd
    assert "https://youtu.be/x" in cmd
    assert str(task) in cmd
    assert captured["cwd"].endswith("SmartSubtitleSync/video_translator")
    assert out.name == "demo_zh.mp4"


def test_run_step2_compose_only_cwd_is_task_dir(tmp_path, monkeypatch):
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        captured["cwd"] = kw.get("cwd")
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda **kw: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    task = tmp_path / "t"
    (task / "downloads").mkdir(parents=True)
    (task / "downloads" / "input.mp4").write_bytes(b"mp4")
    (task / "output").mkdir(parents=True)
    (task / "output" / "demo_zh.mp4").write_bytes(b"mp4")

    out = run_step2(task)
    cmd = " ".join(captured["cmd"])
    assert "--compose-only" in cmd and "--subtitle-mode none" in cmd
    assert Path(captured["cwd"]) == task
    assert out.name == "demo_zh.mp4"


def test_nonzero_exit_raises_with_stderr_tail(tmp_path, monkeypatch):
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda: 3
        proc.returncode = 3
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://youtu.be/x", tmp_path)
    assert "3" in str(ei.value) or "退出" in str(ei.value)


def test_cancel_terminates_process(tmp_path, monkeypatch):
    procs = []

    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe(["..."] * 50)  # 长输出流等取消
        proc.stderr = _Pipe([])
        proc.wait = lambda **kw: 0
        proc.returncode = 0
        proc.terminate = lambda: setattr(proc, "terminated", True)
        procs.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(WorkflowError):
        run_step1("https://youtu.be/x", tmp_path, cancel=cancel)
    assert procs and procs[0].terminated


def test_missing_zh_video_after_step1_raises(tmp_path, monkeypatch):
    def fake_popen(cmd, **kw):
        proc = FakePopen(cmd, **kw)
        proc.stdout = _Pipe()
        proc.stderr = _Pipe([])
        proc.wait = lambda: 0
        proc.returncode = 0
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("TRANSFER_VENV_PYTHON", "/usr/bin/python3")
    (tmp_path / "output").mkdir(parents=True)  # 空目录：无 *_zh.mp4
    with pytest.raises(WorkflowError) as ei:
        run_step1("https://youtu.be/x", tmp_path)
    assert "_zh.mp4" in str(ei.value)
