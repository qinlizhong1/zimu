"""三步工作流的 v2 子进程编排（设计 §6.1：步骤①②经 CLI 子进程，薄壳）。

统一环境后默认用本 venv（sys.executable）；TRANSFER_VENV_PYTHON 仍可
覆盖（例如临时切回 v2 独立 venv 调试）。子进程隔离崩溃，不拖垮 GUI。
"""
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from app.utils.paths import PROJECT_ROOT

V2_PACKAGE_DIR = PROJECT_ROOT / "video_translator"


class WorkflowError(RuntimeError):
    """工作流编排错误（含可读指引）。"""


def v2_python() -> str:
    """v2 解释器：env TRANSFER_VENV_PYTHON > 本 venv；不存在给修复指引。"""
    p = Path(os.environ.get("TRANSFER_VENV_PYTHON", "") or sys.executable)
    if not p.exists():
        raise WorkflowError(
            f"未找到 v2 运行环境: {p}\n"
            f"指引: 设置环境变量 TRANSFER_VENV_PYTHON 指向可用 python"
            f"（默认本应用 venv）")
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


# v2 CLI 吞异常后仍 exit 0 的失败标记行（main.py 各 except/print 分支）
_FAILURE_MARKERS = ("Download failed:", "Pipeline error:", "Error:")


def _run_v2(args: list[str], cwd: Path, cancel: threading.Event | None,
            on_line=None) -> None:
    cmd = [v2_python(), "-m", "video_translator.app.main", *args]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=str(cwd))
    assert proc.stdout is not None
    tail: list[str] = []          # 最近 20 行，出错时给用户看真实原因
    markers: list[str] = []
    for line in proc.stdout:
        line = line.rstrip()
        tail.append(line)
        del tail[:-20]
        if any(line.startswith(m) for m in _FAILURE_MARKERS):
            markers.append(line)
        if on_line is not None:
            on_line(line)
        if cancel is not None and cancel.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise WorkflowError("已取消")
    proc.wait()
    if proc.returncode != 0:
        raise WorkflowError(
            f"v2 命令失败（退出码 {proc.returncode}）: "
            f"{_read_all(proc.stderr)[-200:]}" + " | ".join(tail[-5:]))
    if markers:
        raise WorkflowError(f"v2 执行失败: {markers[-1]}（输出尾部: "
                            f"{' | '.join(tail[-5:])}）")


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


def _workflow_params(**overrides) -> dict:
    """工作流透传参数：显式 kwargs > config.workflow > 内置默认。"""
    from app.utils.config import load_config

    wf = load_config().workflow if hasattr(load_config(), "workflow") else {}
    wf = wf or {}
    defaults = {
        "tts_engine": wf.get("tts_engine", "edge-tts"),
        "tts_speed_up_limit": wf.get("tts_speed_up_limit", 1.53),
        "segment_min": wf.get("segment_min", 15),
        "segment_max": wf.get("segment_max", 35),
    }
    defaults.update({k: v for k, v in overrides.items() if v is not None})
    return defaults


def _is_url(s) -> bool:
    return str(s).replace("\\", "").startswith(("http://", "https://"))


def run_step1(url_or_file, task_dir: Path, python: str | None = None,
              cancel: threading.Event | None = None, on_line=None,
              **params) -> Path:
    """步骤①：下载/导入 → 翻译配音（--subtitle-mode none）。返回配音成片。

    URL 输入先查 URL.done.txt 去重（重复→WorkflowError，GUI 红字提示）；
    成功后才记录（失败可自然重试）。本地文件不入注册表。
    """
    from app.core.workflow import url_registry
    if python is not None:
        os.environ["TRANSFER_VENV_PYTHON"] = python
    is_url = _is_url(url_or_file)
    if is_url and url_registry.url_exists(url_or_file):
        raise WorkflowError(
            f"URL 已处理过（URL.done.txt 有记录），跳过下载: "
            f"{url_registry.normalize_url(url_or_file)}；如需重跑请从"
            f"{url_registry.registry_path()} 删除该行")
    p = _workflow_params(**params)
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    _run_v2([str(url_or_file), "-o", str(task_dir),
             "--subtitle-mode", "none",
             "--tts-engine", str(p["tts_engine"]),
             "--tts-speed-up-limit", str(p["tts_speed_up_limit"]),
             "--segment-min", str(p["segment_min"]),
             "--segment-max", str(p["segment_max"])],
            V2_PACKAGE_DIR, cancel, on_line)
    video = _newest_zh_video(task_dir)
    if is_url:
        url_registry.record_url(url_or_file)  # 记录时机 B：成功后入册
    return video


def run_step2(task_dir: Path, python: str | None = None,
              cancel: threading.Event | None = None, on_line=None,
              **params) -> Path:
    """步骤②：增量重合成（--compose-only，cwd=任务目录，v2 数据目录约定）。

    compose-only 复用既有分段，segment_min/max 不参与。
    执行前清空 tts/ 缓存（全量重录策略）：复用分支会把基准时长记 0，
    汇总与 _zh.json 记账失真；清空后所有段真实两遍计时。
    """
    if python is not None:
        os.environ["TRANSFER_VENV_PYTHON"] = python
    p = _workflow_params(**params)
    task_dir = Path(task_dir)
    tts_dir = task_dir / "tts"
    if tts_dir.exists():
        shutil.rmtree(tts_dir)
    video = _newest_source_video(task_dir)
    _run_v2([str(video), "--compose-only",
             "--tts-engine", str(p["tts_engine"]),
             "--tts-speed-up-limit", str(p["tts_speed_up_limit"]),
             "--subtitle-mode", "none"], task_dir, cancel, on_line)
    return _newest_zh_video(task_dir)
