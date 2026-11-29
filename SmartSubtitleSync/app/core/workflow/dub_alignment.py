"""步骤③配音强制对齐（方案A）：MMS CTC 逐窗口对齐配音音频，替换
window-char-proportional 估算时间。

时间语义：窗口 [t0,t1] 仍是硬边界；窗口内字符时间来自对实际配音音频的
强制对齐（estimated=False, method=engine），失败窗口诚实回退比例估算并记录。

失败分层：
- 引擎/模型不可用（CtcInferencer 加载失败）→ 全部窗口回退，后续窗口不再尝试加载；
- 单窗口对齐/切片异常 → 仅该窗口回退；
- 取消（OperationCancelled）→ 向上传播，不回退。
"""
import subprocess
import threading
from dataclasses import dataclass, replace
from pathlib import Path

from app.core.audio_extractor import TempWorkspace, extract_wav
from app.core.errors import OperationCancelled
from app.core.romanizer import build_chain
from app.core.workflow.window_bridge import WindowSegment, _window_spans
from app.utils.ffmpeg import ffmpeg_bin

FALLBACK_ENGINE = "window_proportional_fallback"


@dataclass
class WindowAlignMeta:
    index: int
    engine: str
    reason: str = ""


class SpanProvider:
    """可调用 span_fn(win) -> (norm, spans)；上下文管理器负责临时音频清理。

    align_fn/slice_fn/extract_fn 可注入（测试）；默认实现为
    extract_wav + ffmpeg 切片 + align_mms（CtcInferencer 全窗口共享一次加载）。
    """

    def __init__(self, video: Path, tmp_base: Path,
                 cancel: threading.Event | None = None, progress=None,
                 align_fn=None, slice_fn=None, extract_fn=None):
        self._video = Path(video)
        self._tmp_base = Path(tmp_base)
        self._cancel = cancel
        self._progress = progress
        self._custom_align = align_fn is not None
        self._align_fn = align_fn or self._align_default
        self._slice_fn = slice_fn or self._slice_default
        self._extract_fn = extract_fn or extract_wav
        self._tmp: Path | None = None
        self._whole_wav: Path | None = None
        self._inferencer = None
        self._engine_dead: str | None = None
        self._total_windows = 0
        self._done_windows = 0
        self.meta: list[WindowAlignMeta] = []

    # ---- 生命周期 ----
    def __enter__(self) -> "SpanProvider":
        self._tmp_ctx = TempWorkspace(self._tmp_base)
        self._tmp = self._tmp_ctx.__enter__()
        self._whole_wav = self._extract_fn(self._video, self._tmp / "whole.wav")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._tmp_ctx.__exit__(exc_type, exc, tb)

    def set_total(self, n: int) -> None:
        self._total_windows = max(1, n)

    # ---- span_fn 契约 ----
    def __call__(self, win: WindowSegment):
        if self._engine_dead:
            return self._fallback(win, "engine_unavailable")
        try:
            if self._cancel is not None and self._cancel.is_set():
                raise OperationCancelled()
            if not self._custom_align:
                self._ensure_inferencer()
            wav = self._slice_fn(win)
            chain = build_chain(win.text)
            result = self._align_fn(wav, chain, self._cancel, self._window_progress())
            spans = self._shift(result.spans, win)
            if not spans:
                raise RuntimeError("对齐返回空 spans")
            self.meta.append(WindowAlignMeta(win.index, result.engine or "mms_ctc"))
            return chain[0], spans
        except OperationCancelled:
            raise
        except Exception as ex:  # noqa: BLE001 单窗口失败仅回退该窗口
            reason = self._engine_dead or str(ex)
            return self._fallback(win, reason)
        finally:
            self._done_windows += 1

    # ---- 内部实现 ----
    def _ensure_inferencer(self):
        if self._inferencer is not None or self._engine_dead:
            return
        try:
            from app.core.ctc_aligner import CtcInferencer
            self._inferencer = CtcInferencer()
        except Exception as ex:  # noqa: BLE001 模型/环境不可用 → 置死并上抛
            self._engine_dead = f"engine_load_failed: {ex}"
            raise

    def _align_default(self, wav, chain, cancel, progress):
        from app.core.ctc_aligner import align_mms
        return align_mms(wav, chain, cancel, progress,
                         inferencer=self._inferencer)

    def _slice_default(self, win: WindowSegment) -> Path:
        out = self._tmp / f"win_{win.index}.wav"
        cmd = [ffmpeg_bin(), "-y", "-i", str(self._whole_wav),
               "-ss", f"{win.t0:.3f}", "-to", f"{win.t1:.3f}",
               "-ac", "1", "-ar", "16000", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0:
            raise RuntimeError(f"窗口音频切片失败: {proc.stderr[-200:]}")
        return out

    def _window_progress(self):
        base = self._done_windows
        total = self._total_windows or (base + 1)

        def wrap(frac):
            if self._progress is not None:
                self._progress((base + max(0.0, min(1.0, float(frac)))) / total)

        return wrap

    def _shift(self, spans, win: WindowSegment):
        out = []
        for s in spans:
            t0 = None if s.t0 is None else min(max(s.t0 + win.t0, win.t0), win.t1)
            t1 = None if s.t1 is None else min(max(s.t1 + win.t0, win.t0), win.t1)
            out.append(replace(s, t0=t0, t1=t1, estimated=False,
                               estimate_strategy=None))
        return out

    def _fallback(self, win: WindowSegment, reason: str):
        self.meta.append(WindowAlignMeta(win.index, FALLBACK_ENGINE, reason))
        return _window_spans(win)
