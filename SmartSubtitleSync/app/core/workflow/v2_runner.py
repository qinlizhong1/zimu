"""三步工作流的 v2 子进程编排（设计 §6.1：步骤①②经 CLI 子进程，薄壳）。

过渡期用 v2 原 venv（Python 3.14，含 edge-tts 补丁）；Task 9 统一后
TRANSFER_VENV_PYTHON 指向本 venv 或删除覆盖。子进程崩溃不拖垮 GUI。
"""
import os
import subprocess
import threading
from pathlib import Path

from app.utils.paths import PROJECT_ROOT

DEFAULT_V2_PYTHON = Path("/Users/doushabao/selftools/transfer_vedio_v2/.venv/bin/python")
V2_PACKAGE_DIR = PROJECT_ROOT / "video_translator"


class WorkflowError(RuntimeError):
    """工作流编排错误（含可读指引）。"""


def v2_python() -> str:
    """v2 解释器：env TRANSFER_VENV_PYTHON > 默认路径；不存在给修复指引。"""
    p = Path(os.environ.get("TRANSFER_VENV_PYTHON", "") or DEFAULT_V2_PYTHON)
    if not p.exists():
        raise WorkflowError(
            f"未找到 v2 运行环境: {p}\n"
            f"指引: 设置环境变量 TRANSFER_VENV_PYTHON 指向 transfer_vedio_v2 "
            f"的 venv python，或在合并完成统一环境后使用本应用 venv")
    return str(p)


def _read_all(stream) -> str:
    if stream is None:
        return ""
    if hasattr(stream, "read"):
        try:
            return stream.read() or ""
        except Exception:
            return ""
    return ""


def _run_v2(args: list[str], cwd: Path, cancel: threading.Event | None) -> None:
    cmd = [v2_python(), "-m", "video_translator.app.main", *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=str(cwd))
    assert proc.stdout is not None
    for _line in proc.stdout:
        if cancel is not None and cancel.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise WorkflowError("已取消")
    proc.wait()
    if proc.returncode != 0:
        tail = _read_all(proc.stderr)[-300:]
        raise WorkflowError(f"v2 命令失败（退出码 {proc.returncode}）: {tail}")


def _newest_zh_video(task_dir: Path) -> Path:
    out_dir = Path(task_dir) / "output"
    vids = sorted(out_dir.glob("*_zh.mp4"), key=lambda p: p.stat().st_mtime)
    if not vids:
        raise WorkflowError(
            f"{out_dir} 下没有 *_zh.mp4——步骤①/② 是否完成？")
    return vids[-1]


def _newest_source_video(task_dir: Path) -> Path:
    vids = sorted(Path(task_dir).glob("downloads/*"), key=lambda p: p.stat().st_mtime)
    vids = [v for v in vids if v.suffix.lower() in
            (".mp4", ".mov", ".mkv", ".avi", ".flv", ".webm")]
    if not vids:
        raise WorkflowError(
            f"{Path(task_dir) / 'downloads'} 下没有源视频——步骤① 是否完成？")
    return vids[-1]


def run_step1(url_or_file, task_dir: Path, python: str | None = None,
              cancel: threading.Event | None = None) -> Path:
    """步骤①：下载/导入 → 翻译配音（--subtitle-mode none）。返回配音成片。"""
    if python is not None:
        os.environ["TRANSFER_VENV_PYTHON"] = python
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    _run_v2([str(url_or_file), "-o", str(task_dir),
             "--subtitle-mode", "none"], V2_PACKAGE_DIR, cancel)
    return _newest_zh_video(task_dir)


def run_step2(task_dir: Path, python: str | None = None,
              cancel: threading.Event | None = None) -> Path:
    """步骤②：增量重合成（--compose-only，cwd=任务目录，v2 数据目录约定）。"""
    if python is not None:
        os.environ["TRANSFER_VENV_PYTHON"] = python
    task_dir = Path(task_dir)
    video = _newest_source_video(task_dir)
    _run_v2([str(video), "--compose-only", "--tts-engine", "edge-tts",
             "--subtitle-mode", "none"], task_dir, cancel)
    return _newest_zh_video(task_dir)
