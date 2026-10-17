"""MMS/wav2vec2 CTC 主引擎（spec §6.2）。

分块推理（默认 30s + 1s 重叠，重叠帧去重）→ log-probs 顺序写入二进制文件
（消费方按 (frames, vocab) 以 np.memmap 只读打开）。帧时长从模型 config
卷积步长积运行时推导，不使用固定假设。

整段对齐（Task 12）：罗马 token 展平为单字符 DP 状态，标点处分块、块间
blank 状态吸收停顿；资源感知分流按实测内存公式（states × min(8000,
frames) × 4B，resources/mms_verification.md）而非音频分钟数。
"""
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

from app.core.errors import OperationCancelled
from app.models.alignment import AlignmentResult, CharSpan, RawScore
from app.utils.config import load_config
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

    def char_id_map(self) -> dict[str, int]:
        """单字符 → token id；多字符特殊符号（<blank> 等）不入映射。"""
        tok = self._processor.tokenizer
        char_list = tok.convert_ids_to_tokens(range(self.vocab))
        return {c: i for i, c in enumerate(char_list) if len(c) == 1}


def estimate_dp_memory(n_states: int, n_frames: int) -> int:
    """DP 表内存估算（字节）。实测公式（resources/mms_verification.md）：
    窗口化分配 states × min(min_window_size=8000, frames) × 4B。"""
    window = min(8000, n_frames)
    return int(n_states) * window * 4


def decide_route(n_states: int, n_frames: int,
                 avail_bytes: int | None = None) -> str:
    """资源感知分流：按内存估算而非音频分钟数（spec §6.3 实测修订版）。

    预算 = 可用内存 × config.aligner.memory_budget_ratio（默认 0.5）。
    """
    if avail_bytes is None:
        avail_bytes = psutil.virtual_memory().available
    cfg = load_config()
    ratio = cfg.aligner.get("memory_budget_ratio", 0.5)
    budget = avail_bytes * ratio
    return "whole" if estimate_dp_memory(n_states, n_frames) <= budget else "anchored"


class _RssSampler:
    """后台线程采样进程 RSS 峰值（对齐 DP 一次性 C 调用无法中途读内存）。"""

    def __init__(self, interval: float = 0.02):
        self.interval = interval
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def _build_ground_truth(rom, inferencer: CtcInferencer):
    """罗马 token → ctc_segmentation 的字符级 ground truth。

    - token 展平为单字符状态（音节 "da" → 'd','a' 两状态）
    - 词表外字母（如 '.'、'-'）被过滤：不入 DP，token 时间由剩余字母决定；
      全部被滤的 token 得不到时间戳
    - 标点（unmappable 单元）处分块，块间由 prepare_token_list 插 blank
      状态吸收停顿
    返回 (utts, token_pos, n_states)：utts 喂 prepare_token_list；
    token_pos[k] = token k 首末在册字母的 ground_truth 索引（无在册字母
    则 None）；n_states 为 ground_truth 总长（含首尾标记）。
    """
    id_of = inferencer.char_id_map()
    boundaries = {u.next_start for u in rom.units if u.kind == "unmappable"}
    utts: list[np.ndarray] = []
    token_pos: list[tuple[int, int] | None] = [None] * len(rom.tokens)
    gt = 2  # ground_truth 前缀 [-1, blank] 占据索引 0、1
    cur: list[int] = []
    for k, token in enumerate(rom.tokens):
        if k in boundaries and cur:
            utts.append(np.array(cur, dtype=np.int64))
            cur = []
            gt += 1  # 块间 blank
        first = last = None
        for ch in token:
            idx = id_of.get(ch)
            if idx is None:
                continue
            cur.append(idx)
            if first is None:
                first = gt
            last = gt
            gt += 1
        token_pos[k] = (first, last) if first is not None else None
    if cur:
        utts.append(np.array(cur, dtype=np.int64))
    return utts, token_pos, gt + 1  # 末尾 blank


def _unit_span(norm, unit, t0, t1, score) -> CharSpan:
    orig_start, orig_end = norm.orig_range_of(unit.orig_start, unit.orig_end)
    raw = None
    if t0 is not None:
        raw = RawScore("mms_ctc", "ctc_seg_avg_logprob", score,
                       context={"token_range": [unit.next_start, unit.next_end]})
    return CharSpan(orig_start=orig_start, orig_end=orig_end, t0=t0, t1=t1,
                    raw_score=raw, method="mms_ctc")


def align_whole(mm_path: Path, meta: dict, chain, cancel,
                inferencer: CtcInferencer | None = None) -> list[CharSpan]:
    """整段 CTC 对齐：memmap lp → 单次 DP → token/单元时间 → 原文 CharSpan。

    chain = (NormalizationResult, RomanizeResult)（build_chain 产物）。
    token t0 = 首字符状态切换时刻，t1 = 末字符状态的下一状态时刻；
    分数 = 该 token 帧区间 char_probs 均值（未校准 log-prob）。
    """
    from ctc_segmentation import (CtcSegmentationParameters, ctc_segmentation,
                                  prepare_token_list)

    norm, rom = chain
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    if inferencer is None:
        inferencer = CtcInferencer()

    utts, token_pos, n_states = _build_ground_truth(rom, inferencer)
    if not utts:  # 讲稿无可对齐字符：全部输出为无时间戳 span
        return [_unit_span(norm, u, None, None, None) for u in rom.units]

    config = CtcSegmentationParameters()
    config.blank = inferencer.ctc_blank_id
    config.index_duration = 1.0 / meta["fps"]
    config.char_list = inferencer._processor.tokenizer.convert_ids_to_tokens(
        range(inferencer.vocab))
    gt_mat, _ = prepare_token_list(config, utts)
    assert len(gt_mat) == n_states, "ground_truth 索引核算与库不一致"

    lp = np.memmap(mm_path, dtype=np.float32, mode="r",
                   shape=(meta["frames"], meta["vocab"]))
    timings, char_probs, _state_list = ctc_segmentation(config, lp, gt_mat)

    fps = meta["fps"]
    n_frames = meta["frames"]
    token_times: list[tuple[float, float, float] | None] = []
    for pos in token_pos:
        if pos is None:
            token_times.append(None)
            continue
        first, last = pos
        t0 = float(timings[first])
        t1 = float(timings[min(last + 1, n_states - 1)])
        f0 = min(int(round(t0 * fps)), n_frames - 1)
        f1 = min(max(int(round(t1 * fps)), f0 + 1), n_frames)
        token_times.append((t0, t1, float(char_probs[f0:f1].mean())))

    spans: list[CharSpan] = []
    for u in rom.units:
        if u.kind == "unmappable" or u.next_start >= u.next_end:
            spans.append(_unit_span(norm, u, None, None, None))
            continue
        got = [token_times[k] for k in range(u.next_start, u.next_end)
               if token_times[k] is not None]
        if not got:
            spans.append(_unit_span(norm, u, None, None, None))
        else:
            score = sum(g[2] for g in got) / len(got)
            spans.append(_unit_span(norm, u, got[0][0], got[-1][1], score))
    return spans


def align_mms(wav: Path, chain, cancel,
              progress=None) -> AlignmentResult:
    """MMS 主引擎编排：推理落盘 → 分流 → 对齐 → 质量初评（spec §6.2/§14.4）。

    meta 记录路由、内存估算与 DP 峰值实测；中间 lp 文件默认用后即删
    （output.keep_intermediates=true 时保留）。
    """
    from app.core import quality

    norm, rom = chain
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    cfg = load_config()
    inferencer = CtcInferencer()
    mm_path = Path(wav).with_suffix(Path(wav).suffix + ".lp.bin")
    try:
        meta = inferencer.logprobs_to_memmap(Path(wav), mm_path, cancel, progress)
        utts, _token_pos, n_states = _build_ground_truth(rom, inferencer)
        est_bytes = estimate_dp_memory(n_states, meta["frames"])
        route = decide_route(n_states, meta["frames"])
        if route == "anchored":
            raise NotImplementedError("锚点两段式对齐由 Task 13 提供")

        proc = psutil.Process()
        base_rss = proc.memory_info().rss
        with _RssSampler() as sampler:
            spans = align_whole(mm_path, meta, chain, cancel,
                                inferencer=inferencer)
        peak_delta = sampler.peak - base_rss

        audio_dur = meta["frames"] / meta["fps"]
        qr = quality.evaluate(spans, len(norm.normalized), audio_dur,
                              "mms_ctc", cfg.quality_thresholds.mms)
        ok = quality.passes_global(qr, cfg.quality_thresholds.mms)
        return AlignmentResult(
            spans=spans, engine="mms_ctc",
            status="PRIMARY_OK" if ok else "PRIMARY_LOCAL_RETRY",
            quality=qr.metrics,
            meta={"route": route, "n_states": n_states,
                  "mem_est_bytes": est_bytes,
                  "mem_peak_delta_bytes": peak_delta,
                  "infer": {"frames": meta["frames"], "fps": meta["fps"],
                            "vocab": meta["vocab"],
                            "elapsed": meta["elapsed"],
                            "params": meta["params"]}},
        )
    finally:
        if not cfg.output.get("keep_intermediates", False) and mm_path.exists():
            mm_path.unlink()
