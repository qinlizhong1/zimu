"""MMS/wav2vec2 CTC 主引擎（spec §6.2）。

分块推理（默认 30s + 1s 重叠，重叠帧去重）→ log-probs 顺序写入二进制文件
（消费方按 (frames, vocab) 以 np.memmap 只读打开）。帧时长从模型 config
卷积步长积运行时推导，不使用固定假设。
"""
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core.errors import OperationCancelled
from app.utils.paths import PROJECT_ROOT, ensure_models_cache

MMS_CONFIG_PATH = PROJECT_ROOT / "resources" / "mms_config.json"


def load_mms_config() -> dict:
    return json.loads(MMS_CONFIG_PATH.read_text(encoding="utf-8"))


@dataclass
class ChunkConfig:
    chunk_seconds: float = 30.0
    overlap_seconds: float = 1.0


class CtcInferencer:
    def __init__(self, model_name: str | None = None):
        ensure_models_cache()
        cfg = load_mms_config()
        self.model_name = model_name or cfg["model_name"]
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        self._processor = Wav2Vec2Processor.from_pretrained(self.model_name)
        self._model = Wav2Vec2ForCTC.from_pretrained(self.model_name)
        self._model.eval()
        self.vocab = len(self._processor.tokenizer.get_vocab())
        # CTC blank = config.pad_token_id（实测 <blank>=0，与 tokenizer pad 不同）
        self.ctc_blank_id = getattr(self._model.config, "pad_token_id", 0)
        strides = self._model.config.conv_stride
        prod = 1
        for s in strides:
            prod *= int(s)
        self._stride_prod = prod
        self._sample_rate = getattr(self._model.config, "sampling_rate", 16000)
        # fps 推导值与 spike 实测值交叉核对
        derived = self._sample_rate / prod
        recorded = cfg.get("fps")
        if recorded and abs(derived - recorded) / recorded > 0.05:
            raise RuntimeError(f"fps 推导值 {derived} 与 spike 实测 {recorded} 不一致")

    @property
    def fps(self) -> float:
        return self._sample_rate / self._stride_prod

    def logprobs_to_memmap(self, wav_path: Path, out_bin: Path,
                           cancel: threading.Event,
                           progress=None,
                           chunk_seconds: float | None = None,
                           overlap_seconds: float | None = None) -> dict:
        """分块前向，log-softmax 后顺序写二进制；返回 {frames, vocab, fps, ...}。"""
        import soundfile as sf
        import torch

        cfg = ChunkConfig(
            chunk_seconds=chunk_seconds or ChunkConfig.chunk_seconds,
            overlap_seconds=overlap_seconds if overlap_seconds is not None
            else ChunkConfig.overlap_seconds)
        t0 = time.monotonic()
        out_bin = Path(out_bin)
        out_bin.parent.mkdir(parents=True, exist_ok=True)
        info = sf.info(str(wav_path))
        if info.samplerate != self._sample_rate:
            raise ValueError(f"音频采样率 {info.samplerate} != 模型要求 {self._sample_rate}")
        sr = self._sample_rate
        chunk_samples = int(cfg.chunk_seconds * sr)
        overlap_samples = int(cfg.overlap_seconds * sr)
        drop_frames = round(cfg.overlap_seconds * self.fps)
        total_samples = info.frames

        written_frames = 0
        with sf.SoundFile(str(wav_path)) as fh, open(out_bin, "wb") as out:
            pos = 0
            chunk_idx = 0
            while pos < total_samples:
                if cancel is not None and cancel.is_set():
                    raise OperationCancelled()
                # 窗口 = [pos-ov, pos+chunk+ov)：两侧各留 overlap 作感受野上下文；
                # 只写出帧索引落在 [pos, pos+chunk) 的内容帧，上下文帧丢弃
                start = max(0, pos - (overlap_samples if chunk_idx > 0 else 0))
                fh.seek(start)
                want = (pos - start) + chunk_samples + overlap_samples
                n_read = min(want, total_samples - start)
                wav = fh.read(n_read, dtype="float32", always_2d=False)
                inputs = self._processor(wav, sampling_rate=sr, return_tensors="pt")
                with torch.no_grad():
                    logits = self._model(**inputs).logits
                lp = torch.log_softmax(logits, dim=-1).squeeze(0).numpy().astype(np.float32)
                stride = self._stride_prod
                drop_lead = (pos - start) // stride
                remaining_samples = total_samples - pos
                content_frames = min(
                    -(-chunk_samples // stride),       # ceil：帧 i 覆盖 [i*s,(i+1)*s)
                    -(-min(chunk_samples, remaining_samples) // stride),
                    lp.shape[0] - drop_lead,
                )
                block = lp[drop_lead:drop_lead + max(content_frames, 0)]
                if block.shape[0] > 0:
                    out.write(block.tobytes())
                    written_frames += block.shape[0]
                pos += chunk_samples
                chunk_idx += 1
                if progress:
                    progress(min(pos / total_samples, 1.0))
        elapsed = time.monotonic() - t0
        return {
            "frames": written_frames, "vocab": self.vocab, "fps": self.fps,
            "elapsed": round(elapsed, 3),
            "params": {"chunk_seconds": cfg.chunk_seconds,
                       "overlap_seconds": cfg.overlap_seconds,
                       "model": self.model_name},
        }
