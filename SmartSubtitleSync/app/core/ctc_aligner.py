"""MMS/wav2vec2 CTC 主引擎（spec §6.2）。

分块推理（默认 30s + 1s 重叠，重叠帧去重）→ log-probs 顺序写入二进制文件
（消费方按 (frames, vocab) 以 np.memmap 只读打开）。帧时长从模型 config
卷积步长积运行时推导，不使用固定假设。

整段对齐（Task 12）：罗马 token 展平为单字符 DP 状态，标点处分块、块间
blank 状态吸收停顿；资源感知分流按实测内存公式（states × min(8000,
frames) × 4B，resources/mms_verification.md）而非音频分钟数。
"""
import json
import logging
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

logger = logging.getLogger(__name__)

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

        # 优先离线加载：模型已缓存于 models_cache/；transformers 默认会先向
        # huggingface.co 发 HEAD 检查更新，DNS 污染时挂死在 SYN_SENT（1361 假死根因）
        try:
            self._processor = Wav2Vec2Processor.from_pretrained(
                self.model_name, local_files_only=True)
            self._model = Wav2Vec2ForCTC.from_pretrained(
                self.model_name, local_files_only=True)
        except Exception as ex:  # noqa: BLE001 本地缓存缺失 → 显式联网下载
            logger.warning("MMS 本地缓存缺失（%s），回退联网下载: %s",
                           self.model_name, ex)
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


def _punct_ranges(rom, tok_start: int, tok_end: int) -> list[tuple[int, int]]:
    """token 窗口内按标点（unmappable 单元）切分的 token range 列表。"""
    ranges = []
    s = tok_start
    for u in rom.units:
        b = u.next_start
        if u.kind == "unmappable" and tok_start < b < tok_end:
            ranges.append((s, b))
            s = b
    ranges.append((s, tok_end))
    return ranges


def _build_ground_truth(rom, inferencer: CtcInferencer,
                        ranges: list[tuple[int, int]] | None = None):
    """罗马 token → ctc_segmentation 的字符级 ground truth。

    - token 展平为单字符状态（音节 "da" → 'd','a' 两状态）
    - 词表外字母（如 '.'、'-'）被过滤：不入 DP，token 时间由剩余字母决定；
      全部被滤的 token 得不到时间戳
    - 每个 range 一个"句"块，块间由 prepare_token_list 插 blank 状态
    返回 (utts, token_pos, n_states)：utts 喂 prepare_token_list；
    token_pos[k] = token k 首末在册字母的 ground_truth 索引（窗口外或无
    在册字母则 None）；n_states 为 ground_truth 总长（含首尾标记与块间
    blank）。布局：[-1, blank, L1, blank, L2, ..., blank]。
    """
    id_of = inferencer.char_id_map()
    if ranges is None:
        ranges = _punct_ranges(rom, 0, len(rom.tokens))
    utts: list[np.ndarray] = []
    token_pos: list[tuple[int, int] | None] = [None] * len(rom.tokens)
    gt = 2  # ground_truth 前缀 [-1, blank] 占据索引 0、1
    for rs, re_ in ranges:
        cur: list[int] = []
        for k in range(rs, re_):
            first = last = None
            for ch in rom.tokens[k]:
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
            gt += 1  # 块间/末尾 blank
    return utts, token_pos, gt


def _unit_span(norm, unit, t0, t1, score) -> CharSpan:
    orig_start, orig_end = norm.orig_range_of(unit.orig_start, unit.orig_end)
    raw = None
    if t0 is not None:
        raw = RawScore("mms_ctc", "ctc_seg_avg_logprob", score,
                       context={"token_range": [unit.next_start, unit.next_end]})
    # unmappable（标点等）method=""：结构性不可对齐，不计入覆盖率分母
    method = "" if unit.kind == "unmappable" else "mms_ctc"
    return CharSpan(orig_start=orig_start, orig_end=orig_end, t0=t0, t1=t1,
                    raw_score=raw, method=method)


def _ctc_config(inferencer: CtcInferencer, fps: float):
    from ctc_segmentation import CtcSegmentationParameters

    config = CtcSegmentationParameters()
    config.blank = inferencer.ctc_blank_id
    config.index_duration = 1.0 / fps
    config.char_list = inferencer._processor.tokenizer.convert_ids_to_tokens(
        range(inferencer.vocab))
    return config


def _map_token_times(timings, char_probs, token_pos, n_states, fps,
                     t_offset=0.0) -> list[tuple[float, float, float] | None]:
    """DP 输出 → token 时间三元组 (t0, t1, avg_logprob)，t_offset 为窗口偏移。"""
    out = []
    n_frames = len(char_probs)
    for pos in token_pos:
        if pos is None:
            out.append(None)
            continue
        first, last = pos
        t0 = float(timings[first]) + t_offset
        t1 = float(timings[min(last + 1, n_states - 1)]) + t_offset
        f0 = min(int(round((t0 - t_offset) * fps)), n_frames - 1)
        f1 = min(max(int(round((t1 - t_offset) * fps)), f0 + 1), n_frames)
        out.append((t0, t1, float(char_probs[f0:f1].mean())))
    return out


def _align_token_window(lp, f_start: int, f_end: int, rom, ranges,
                        inferencer: CtcInferencer, fps: float):
    """帧窗口 [f_start, f_end) 内对 ranges 全精度 DP（整段与分段共用核心）。

    返回 (token_times, n_states)：token_times 全 token 长度（窗口外 None），
    时间已加回窗口偏移。窗口内无可对齐字符时 n_states=0。
    """
    from ctc_segmentation import ctc_segmentation, prepare_token_list

    utts, token_pos, n_states = _build_ground_truth(rom, inferencer, ranges)
    if not utts:
        return [None] * len(rom.tokens), 0
    config = _ctc_config(inferencer, fps)
    gt_mat, _ = prepare_token_list(config, utts)
    assert len(gt_mat) == n_states, "ground_truth 索引核算与库不一致"
    timings, char_probs, _sl = ctc_segmentation(config, lp[f_start:f_end], gt_mat)
    return _map_token_times(timings, char_probs, token_pos, n_states, fps,
                            t_offset=f_start / fps), n_states


def _spans_from_token_times(norm, rom, token_times,
                            failed_tokens=frozenset()) -> list[CharSpan]:
    """token 时间 → 原文 CharSpan（unmappable 单元输出无时间戳 span）。"""
    spans: list[CharSpan] = []
    for u in rom.units:
        if u.kind == "unmappable" or u.next_start >= u.next_end:
            spans.append(_unit_span(norm, u, None, None, None))
            continue
        got = [token_times[k] for k in range(u.next_start, u.next_end)
               if token_times[k] is not None]
        if got:
            score = sum(g[2] for g in got) / len(got)
            spans.append(_unit_span(norm, u, got[0][0], got[-1][1], score))
        else:
            span = _unit_span(norm, u, None, None, None)
            if any(k in failed_tokens for k in range(u.next_start, u.next_end)):
                span.needs_review = True
                span.review_reason = "segment_align_failed"
            spans.append(span)
    return spans


def align_whole(mm_path: Path, meta: dict, chain, cancel,
                inferencer: CtcInferencer | None = None) -> list[CharSpan]:
    """整段 CTC 对齐：memmap lp → 单次 DP → token/单元时间 → 原文 CharSpan。

    chain = (NormalizationResult, RomanizeResult)（build_chain 产物）。
    token t0 = 首字符状态切换时刻，t1 = 末字符状态的下一状态时刻；
    分数 = 该 token 帧区间 char_probs 均值（未校准 log-prob）。
    """
    norm, rom = chain
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    if inferencer is None:
        inferencer = CtcInferencer()
    lp = np.memmap(mm_path, dtype=np.float32, mode="r",
                   shape=(meta["frames"], meta["vocab"]))
    token_times, _ = _align_token_window(
        lp, 0, meta["frames"], rom,
        _punct_ranges(rom, 0, len(rom.tokens)), inferencer, meta["fps"])
    return _spans_from_token_times(norm, rom, token_times)


def align_mms(wav: Path, chain, cancel,
              progress=None, inferencer: CtcInferencer | None = None) -> AlignmentResult:
    """MMS 主引擎编排：推理落盘 → 分流 → 对齐 → 质量初评（spec §6.2/§14.4）。

    inferencer 可注入（多窗口共享一次模型加载）；None 时自行加载。
    meta 记录路由、内存估算与 DP 峰值实测；中间 lp 文件默认用后即删
    （output.keep_intermediates=true 时保留）。
    """
    from app.core import quality

    norm, rom = chain
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    cfg = load_config()
    if inferencer is None:
        inferencer = CtcInferencer()
    mm_path = Path(wav).with_suffix(Path(wav).suffix + ".lp.bin")
    try:
        meta = inferencer.logprobs_to_memmap(Path(wav), mm_path, cancel, progress)
        utts, _token_pos, n_states = _build_ground_truth(rom, inferencer)
        est_bytes = estimate_dp_memory(n_states, meta["frames"])
        route = decide_route(n_states, meta["frames"])

        proc = psutil.Process()
        base_rss = proc.memory_info().rss
        with _RssSampler() as sampler:
            if route == "anchored":
                spans = align_anchored(mm_path, meta, chain, cancel, progress,
                                       inferencer=inferencer)
            else:
                spans = align_whole(mm_path, meta, chain, cancel,
                                    inferencer=inferencer)
        peak_delta = sampler.peak - base_rss

        anchor_meta = {k: meta.pop(k) for k in list(meta)
                       if k.startswith("anchor")}
        audio_dur = meta["frames"] / meta["fps"]
        effective = sum(1 for s in spans if s.method != "")
        qr = quality.evaluate(spans, effective, audio_dur,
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
                            "params": meta["params"]},
                  **anchor_meta},
        )
    finally:
        if not cfg.output.get("keep_intermediates", False) and mm_path.exists():
            mm_path.unlink()


# ---------------------------------------------------------------------------
# 锚点两段式（长音频，spec §6.3 细则）
# ---------------------------------------------------------------------------

_SENTENCE_END = "。！？；"

DEFAULT_ANCHOR_THRESHOLDS = {
    "min_score": -1.5,
    "min_speed": 0.5,
    "max_speed": 12.0,
    "max_gap_seconds": 30.0,
}


@dataclass
class AnchorResult:
    """粗对齐锚点：锚点句首 token 索引 + 音频区间 + 置信分数（未校准）。"""
    token_idx: int
    t0: float
    t1: float
    score: float


@dataclass
class Segment:
    """对齐分段（锚点间隔）；记录字段对应 spec §6.3 细则 7。"""
    segment_id: int
    tok_range: tuple[int, int]
    audio_range: tuple[float, float]
    anchor_source: str
    retries: int = 0
    fail_reason: str | None = None


def _sentence_ranges(norm) -> list[tuple[int, int]]:
    """规范化文本按强标点（。！？；）切句，返回规范化字符区间。"""
    text = norm.normalized
    ranges = []
    s = 0
    for i, ch in enumerate(text):
        if ch in _SENTENCE_END:
            ranges.append((s, i + 1))
            s = i + 1
    if s < len(text):
        ranges.append((s, len(text)))
    return ranges


def _sentence_token_ranges(norm, rom) -> list[tuple[int, int]]:
    """句子 → token range（无可映射 token 的句子跳过）。"""
    out = []
    for s, e in _sentence_ranges(norm):
        sp = rom.token_span_of_norm(s, e)
        if sp is not None:
            out.append(sp)
    return out


def select_anchor_sentences(norm, target_span_seconds: float = 180.0,
                            chars_per_second: float = 3.5) -> list[int]:
    """每隔约 target_span_seconds 预估语音取一句首（spec §6.3 细则 1）。

    返回锚点句首的规范化偏移；语速假设 3.5 字/s（memory spike 实测口径）。
    """
    anchors: list[int] = []
    acc = 0.0
    for s, e in _sentence_ranges(norm):
        if not anchors or acc >= target_span_seconds:
            anchors.append(s)
            acc = 0.0
        acc += (e - s) / chars_per_second
    return anchors


def coarse_align_anchors(mm_path: Path, meta: dict, chain,
                         anchor_tok_idx: list[int], cancel,
                         inferencer: CtcInferencer | None = None
                         ) -> list[AnchorResult]:
    """稀疏锚点句对全音频粗对齐（锚点状态数小，DP 矩阵小）。"""
    from ctc_segmentation import (ctc_segmentation, determine_utterance_segments,
                                  prepare_token_list)

    norm, rom = chain
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    if inferencer is None:
        inferencer = CtcInferencer()
    wanted = set(anchor_tok_idx)
    ranges = [(ts, te) for ts, te in _sentence_token_ranges(norm, rom)
              if ts in wanted]
    if not ranges:
        return []
    utts, _token_pos, _n_states = _build_ground_truth(rom, inferencer, ranges)
    config = _ctc_config(inferencer, meta["fps"])
    gt_mat, utt_begin = prepare_token_list(config, utts)
    lp = np.memmap(mm_path, dtype=np.float32, mode="r",
                   shape=(meta["frames"], meta["vocab"]))
    timings, char_probs, _sl = ctc_segmentation(config, lp, gt_mat)
    texts = [rom.tokens[ts:te] for ts, te in ranges]
    segments = determine_utterance_segments(config, utt_begin, char_probs,
                                            timings, texts)
    return [AnchorResult(ts, float(a), float(b), float(c))
            for (ts, _te), (a, b, c) in zip(ranges, segments)]


def trust_anchors(anchors: list[AnchorResult], fps: float, thresholds: dict,
                  dropped: list | None = None) -> list[AnchorResult]:
    """五维检查（spec §6.3 细则 3）：分数 / 时长 / 单调 / 相邻速度 / 间隔。

    顺序贪心：与最近保留锚点冲突者丢弃（重复句漂移主因），原因记入 dropped。
    """
    th = dict(DEFAULT_ANCHOR_THRESHOLDS)
    th.update(thresholds or {})
    kept: list[AnchorResult] = []
    for a in sorted(anchors, key=lambda x: x.token_idx):
        reasons = []
        if a.score < th["min_score"]:
            reasons.append(f"score {a.score:.2f}")
        if a.t1 - a.t0 < 1.0 / fps:
            reasons.append("duration<1frame")
        if kept:
            p = kept[-1]
            dt = a.t0 - p.t0
            if dt <= 0:
                reasons.append("time-reversed")
            else:
                d_tok = a.token_idx - p.token_idx
                speed = d_tok / dt
                if not th["min_speed"] <= speed <= th["max_speed"]:
                    reasons.append(f"speed {speed:.1f}")
                # 音频覆盖：锚点间隔须能被块间文本解释（min_speed 速率的
                # 时长下限）；绝对下限 max_gap_seconds 仅约束近距锚点——
                # 稀疏锚点按设计间隔 ~target_span，不能用绝对值误杀
                hole = a.t0 - p.t1
                explainable = max(th["max_gap_seconds"],
                                  d_tok / th["min_speed"])
                if hole > explainable:
                    reasons.append(f"gap {hole:.1f}s")
        if reasons:
            if dropped is not None:
                dropped.append({"token_idx": a.token_idx, "reasons": reasons})
        else:
            kept.append(a)
    return kept


def plan_segments(anchors: list[AnchorResult], audio_end: float,
                  n_tokens: int) -> list[Segment]:
    """锚点 → 分段表；首锚前 / 末锚后独立成段（spec §6.3 细则 2）。

    段边界取锚点 t0：锚点句的音频归属其所在段（t1 边界会把锚点句
    自身的音频排除在段窗口外）。
    """
    anchors = sorted(anchors, key=lambda a: a.token_idx)
    segs: list[Segment] = []
    prev_tok, prev_audio = 0, 0.0
    for i, a in enumerate(anchors):
        if a.token_idx >= n_tokens:
            break
        nxt = anchors[i + 1] if i + 1 < len(anchors) else None
        if a.token_idx > prev_tok:
            segs.append(Segment(len(segs), (prev_tok, a.token_idx),
                                (prev_audio, a.t0), "head"))
        end_tok = min(nxt.token_idx, n_tokens) if nxt else n_tokens
        end_audio = nxt.t0 if nxt else audio_end
        segs.append(Segment(len(segs), (a.token_idx, end_tok),
                            (a.t0, end_audio), f"anchor:{a.token_idx}"))
        prev_tok, prev_audio = end_tok, end_audio
    if not segs:
        segs.append(Segment(0, (0, n_tokens), (0.0, audio_end), "whole"))
    return segs


def _states_for_window(rom, inferencer: CtcInferencer, ts: int, te: int) -> int:
    """窗口内 DP 状态数（含 blank 与首尾标记），不实际跑 DP。"""
    _, _, n_states = _build_ground_truth(rom, inferencer,
                                         _punct_ranges(rom, ts, te))
    return n_states


def _bound_segments(segs, rom, inferencer, sent_tok, fps, budget):
    """锚点不可靠导致超大段时，按句边界递归二分至 DP 估算 ≤ 预算。

    spec §6.3 细则 4 的落地策略：锚点被拒后不退化为无界整段 DP，
    而是句边界二分 + 音频按 token 比例分配窗口（均匀语速假设，
    偏差由段重试的窗口外扩与 needs_review 兜底）。
    """
    out: list[Segment] = []
    stack = list(segs)
    while stack:
        s = stack.pop()
        ts, te = s.tok_range
        frames = max(1, int((s.audio_range[1] - s.audio_range[0]) * fps))
        n_states = _states_for_window(rom, inferencer, ts, te)
        splittable = [b for b in (t[0] for t in sent_tok) if ts < b < te]
        if (estimate_dp_memory(n_states, frames) <= budget
                or te - ts < 2 or not splittable):
            out.append(s)
            continue
        cut = min(splittable, key=lambda b: abs(b - (ts + te) // 2))
        frac = (cut - ts) / (te - ts)
        a_cut = s.audio_range[0] + frac * (s.audio_range[1] - s.audio_range[0])
        stack.append(Segment(-1, (ts, cut), (s.audio_range[0], a_cut),
                             s.anchor_source + "/split"))
        stack.append(Segment(-1, (cut, te), (a_cut, s.audio_range[1]),
                             s.anchor_source + "/split"))
    return [Segment(i, g.tok_range, g.audio_range, g.anchor_source,
                    g.retries, g.fail_reason)
            for i, g in enumerate(out)]


def _orig_range_of_tokens(norm, rom, ts: int, te: int) -> list[int] | None:
    us = [u for u in rom.units
          if u.kind != "unmappable" and ts <= u.next_start < te]
    if not us:
        return None
    ns = min(u.orig_start for u in us)
    ne = max(u.orig_end for u in us)
    o0, o1 = norm.orig_range_of(ns, ne)
    return [o0, o1]


def align_anchored(mm_path: Path, meta: dict, chain, cancel, progress=None,
                   inferencer: CtcInferencer | None = None) -> list[CharSpan]:
    """锚点两段式：粗对齐定窗 → 分段全精度 DP → 合并（spec §6.3 细则 5-8）。

    每段上下文前后各扩 1 句，合并时仅取段核心 token 的时间（重叠区以
    全精度结果为准）；段重试上限 2（每次音频窗口外扩 2s），仍失败则该段
    needs_review。分段记录写入 meta["anchor_segments"] 等键。
    """
    norm, rom = chain
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    if inferencer is None:
        inferencer = CtcInferencer()
    fps = meta["fps"]
    n_frames = meta["frames"]
    audio_end = n_frames / fps

    anchor_set = set(select_anchor_sentences(norm))
    sent_tok = _sentence_token_ranges(norm, rom)
    anchor_tok = [rom.token_span_of_norm(s, e)[0]
                  for s, e in _sentence_ranges(norm)
                  if s in anchor_set and rom.token_span_of_norm(s, e)]
    coarse = coarse_align_anchors(mm_path, meta, chain, anchor_tok, cancel,
                                  inferencer=inferencer)
    dropped_info: list[dict] = []
    cfg = load_config()
    trusted = trust_anchors(coarse, fps, cfg.aligner.get("anchor", {}),
                            dropped=dropped_info)
    segs = plan_segments(trusted, audio_end, len(rom.tokens))
    budget = (psutil.virtual_memory().available
              * cfg.aligner.get("memory_budget_ratio", 0.5))
    segs = _bound_segments(segs, rom, inferencer, sent_tok, fps, budget)
    lp = np.memmap(mm_path, dtype=np.float32, mode="r",
                   shape=(n_frames, meta["vocab"]))

    token_times: list = [None] * len(rom.tokens)
    failed_tokens: set = set()
    records: list[dict] = []
    for seg in segs:
        if cancel is not None and cancel.is_set():
            raise OperationCancelled()
        cs, ce = seg.tok_range
        if ce <= cs:
            continue
        overlap = [j for j, (ts, te) in enumerate(sent_tok)
                   if te > cs and ts < ce]
        j0, j1 = overlap[0], overlap[-1]
        ctx_s = sent_tok[j0 - 1][0] if j0 > 0 else sent_tok[j0][0]
        ctx_e = sent_tok[j1 + 1][1] if j1 + 1 < len(sent_tok) else sent_tok[j1][1]
        ranges = _punct_ranges(rom, ctx_s, ctx_e)

        fail = None
        tt = None
        n_states = 0
        retries = 0
        for attempt in range(3):  # 初次 + 重试上限 2
            retries = attempt
            pad = attempt * 2.0  # 窗口外扩，容纳锚点边界漂移
            a0 = max(0.0, seg.audio_range[0] - pad)
            a1 = min(audio_end, seg.audio_range[1] + pad)
            f0 = max(0, int(a0 * fps))
            f1 = min(n_frames, max(f0 + 1, int(round(a1 * fps))))
            try:
                tt, n_states = _align_token_window(lp, f0, f1, rom, ranges,
                                                   inferencer, fps)
                fail = None
                break
            except Exception as ex:
                fail = f"{type(ex).__name__}: {ex}"
        if tt is None:
            failed_tokens.update(range(cs, ce))
        else:
            for k in range(cs, ce):
                token_times[k] = tt[k]
        records.append({
            "segment_id": seg.segment_id,
            "tok_range": list(seg.tok_range),
            "audio_range": list(seg.audio_range),
            "orig_range": _orig_range_of_tokens(norm, rom, cs, ce),
            "anchor_source": seg.anchor_source,
            "retries": retries,
            "fail_reason": fail,
            "n_states": n_states,
            "mem_est_bytes": estimate_dp_memory(
                max(n_states, 1),
                max(1, int((seg.audio_range[1] - seg.audio_range[0]) * fps))),
        })
        if progress:
            progress((seg.segment_id + 1) / len(segs))

    meta["anchor_segments"] = records
    meta["anchors_dropped"] = dropped_info
    spans = _spans_from_token_times(norm, rom, token_times, failed_tokens)
    ts_sorted = [s.t0 for s in spans if s.t0 is not None]
    meta["anchor_merge"] = {
        "count_reversed": sum(1 for a, b in zip(ts_sorted, ts_sorted[1:])
                              if b < a - 1e-9),
    }
    return spans
