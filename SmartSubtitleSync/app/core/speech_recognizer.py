"""faster-whisper 备用识别器（spec §7）。

保留 ASR 原始时间戳，不做任何推导；模型参数全部记入 AsrResult.params
供报告与复核。进度仅在完成时回调（禁止定时假进度）。
"""
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.core.errors import OperationCancelled
from app.utils.config import load_config
from app.utils.paths import ensure_models_cache


@dataclass
class AsrToken:
    text: str
    t0: float
    t1: float


@dataclass
class AsrSegment:
    text: str
    t0: float
    t1: float
    tokens: list[AsrToken] = field(default_factory=list)


@dataclass
class AsrResult:
    segments: list[AsrSegment] = field(default_factory=list)
    language: str = ""
    model_name: str = ""
    params: dict = field(default_factory=dict)
    elapsed: float = 0.0
    raw_text: str = ""


def transcribe(wav: Path, model_size: str | None = None,
               cancel: threading.Event | None = None,
               progress=None) -> AsrResult:
    """wav → 词级时间戳转写结果。取消在模型加载前与段迭代中检查。"""
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    cfg = load_config()
    model_size = model_size or cfg.asr.get("model_size", "small")
    compute_type = cfg.asr.get("compute_type", "int8")
    ensure_models_cache()
    from faster_whisper import WhisperModel

    t0 = time.monotonic()
    model = WhisperModel(model_size, device="cpu", compute_type=compute_type)
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    segments_iter, info = model.transcribe(str(wav), word_timestamps=True)
    out_segs: list[AsrSegment] = []
    for seg in segments_iter:
        if cancel is not None and cancel.is_set():
            raise OperationCancelled()
        toks = [AsrToken(w.word, float(w.start), float(w.end))
                for w in (seg.words or [])]
        out_segs.append(AsrSegment(seg.text, float(seg.start), float(seg.end),
                                   toks))
    elapsed = time.monotonic() - t0
    if progress:
        progress(1.0)
    return AsrResult(
        segments=out_segs, language=info.language, model_name=model_size,
        params={"model_size": model_size, "compute_type": compute_type,
                "word_timestamps": True, "device": "cpu",
                "language_detected": info.language},
        elapsed=round(elapsed, 3),
        raw_text="".join(s.text for s in out_segs),
    )
