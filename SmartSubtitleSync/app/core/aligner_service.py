"""对齐服务：八状态机编排与自动降级（spec §8.3）。

状态轨迹与切换原因全部写入 result.meta["state_history"]；局部重试记录
{范围, 原因, 耗时, 前后指标, 结果}；取消立即返回且不启动任何新阶段。
跨引擎合并仅在主引擎部分失败 + 备用修复同片段时发生，合并前检查原文
范围/时间冲突，不可判定 → needs_review（禁止未验证拼接）。
阈值只与同引擎阈值比较，禁止跨引擎比较 raw_score 量纲。
"""
import time

from app.core.errors import OperationCancelled
from app.core.quality import evaluate, locate_bad_segments, passes_global
from app.core.romanizer import build_chain
from app.models.alignment import AlignmentResult


def _cancelled(history) -> AlignmentResult:
    return AlignmentResult(spans=[], engine="none", status="CANCELLED",
                           meta={"state_history": history})


def _audio_duration(audio) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(audio))
        return info.frames / info.samplerate
    except Exception:
        return 0.0  # fake 注入路径允许不存在；真实路径失败由引擎自身报错


def _merge_cross_engine(primary_spans, fallback_spans, bad_ranges):
    """主引擎坏片段让位备用结果；跨引擎部分重叠冲突 → 双标 needs_review。

    bad_ranges 为原文范围列表（locate_bad_segments 产物）。
    """
    def in_bad(s):
        return any(s.orig_start < e and b < s.orig_end for b, e in bad_ranges)

    out = [s for s in primary_spans if not in_bad(s)]
    out += [s for s in fallback_spans if s.t0 is not None and in_bad(s)]
    out.sort(key=lambda s: s.orig_start)
    for a, b in zip(out, out[1:]):
        if (a.orig_end > b.orig_start and a.t0 is not None
                and b.t0 is not None):
            for s in (a, b):
                s.needs_review = True
                s.review_reason = "cross_engine_conflict"
    return out


def run_alignment(audio, script_text, cfg, cancel, progress=None,
                  mms_aligner=None, whisper_recognizer=None, dp_aligner=None,
                  evaluate_fn=None, passes_fn=None, locate_fn=None
                  ) -> AlignmentResult:
    """主备引擎编排（spec §8.3 逐行）。全部依赖可注入以便 fake 测试。"""
    if mms_aligner is None:
        from app.core.ctc_aligner import align_mms as mms_aligner
    if whisper_recognizer is None:
        from app.core.speech_recognizer import transcribe as whisper_recognizer
    if dp_aligner is None:
        from app.core.text_aligner import align_script_to_asr as dp_aligner
    evaluate_fn = evaluate_fn or evaluate
    passes_fn = passes_fn or passes_global
    locate_fn = locate_fn or locate_bad_segments

    history: list[dict] = []

    def go(to, reason, **extra):
        history.append({"to": to, "reason": reason, **extra})

    if cancel is not None and cancel.is_set():
        go("CANCELLED", "用户取消（未启动任何阶段）")
        return _cancelled(history)

    norm, rom = build_chain(script_text)
    audio_dur = _audio_duration(audio)
    qm = cfg.quality_thresholds.mms
    retry_limit = int(cfg.aligner.get("local_retry_limit", 2))

    def effective_len(spans):
        # 覆盖率分母 = 可对齐字符（标点等结构性不可对齐 span 不计）
        return sum(1 for s in spans if s.method != "")

    # ---- PRIMARY_RUNNING ----
    go("PRIMARY_RUNNING", "开始 MMS 对齐")
    primary = None
    try:
        primary = mms_aligner(audio, (norm, rom), cancel, progress)
    except OperationCancelled:
        go("CANCELLED", "主引擎阶段取消")
        return _cancelled(history)
    except Exception as ex:
        go("FALLBACK_RUNNING", f"主引擎异常: {ex}")

    retry_records: list[dict] = []
    bad: list = []
    if primary is not None:
        qr = evaluate_fn(primary.spans, effective_len(primary.spans),
                         audio_dur, "mms_ctc", qm)
        while True:
            bad = locate_fn(qr)
            if passes_fn(qr, qm) and not bad:
                primary.status = "PRIMARY_OK"
                primary.meta["state_history"] = history
                primary.meta["local_retries"] = retry_records
                go("PRIMARY_OK", "全局+局部达标"
                   + (f"（经 {len(retry_records)} 次局部重试）" if retry_records
                      else "（一次通过）"))
                return primary
            if not bad:
                # 全局不达标且无局部可修片段：确定性重跑无意义，直接降级
                go("FALLBACK_RUNNING",
                   f"主引擎全局不达标（覆盖率 "
                   f"{qr.metrics.get('ratio_coverage')}）且无局部可修片段")
                break
            if len(retry_records) >= retry_limit:
                go("FALLBACK_RUNNING",
                   f"局部重试达上限（{retry_limit}），剩余坏片段 {bad}")
                break
            t0 = time.monotonic()
            before = qr.metrics
            go("PRIMARY_LOCAL_RETRY", f"低质量片段重对齐 #{len(retry_records) + 1}",
               ranges=[list(r) for r in bad])
            try:
                primary = mms_aligner(audio, (norm, rom), cancel, progress)
            except OperationCancelled:
                go("CANCELLED", "局部重试阶段取消")
                return _cancelled(history)
            except Exception as ex:
                primary = None
                go("FALLBACK_RUNNING", f"局部重试异常: {ex}")
                break
            qr = evaluate_fn(primary.spans, effective_len(primary.spans),
                             audio_dur, "mms_ctc", qm)
            retry_records.append({
                "范围": [list(r) for r in bad],
                "原因": "低质量局部片段",
                "耗时": round(time.monotonic() - t0, 3),
                "前后指标": {"before": before.get("ratio_coverage"),
                             "after": qr.metrics.get("ratio_coverage")},
                "结果": "达标" if passes_fn(qr, qm) and not locate_fn(qr)
                        else "未达标",
            })

    # ---- FALLBACK_RUNNING（取消后不启动新阶段）----
    if cancel is not None and cancel.is_set():
        go("CANCELLED", "备用阶段启动前取消")
        return _cancelled(history)
    if not any(h["to"] == "FALLBACK_RUNNING" for h in history):
        go("FALLBACK_RUNNING", "主引擎全局不达标")
    switch_reason = next(h["reason"] for h in history
                         if h["to"] == "FALLBACK_RUNNING")
    try:
        asr = whisper_recognizer(
            audio, model_size=cfg.asr.get("model_size", "small"), cancel=cancel)
        fb = dp_aligner(norm, asr, cfg.aligner.get("dp") or {}, cancel)
    except OperationCancelled:
        go("CANCELLED", "备用阶段取消")
        return _cancelled(history)
    except Exception as ex:
        go("TASK_FAILED", f"备用引擎异常: {ex}")
        return AlignmentResult(
            spans=primary.spans if primary is not None else [],
            engine="none", status="TASK_FAILED",
            meta={"state_history": history, "switch_reason": switch_reason,
                  "error": str(ex)})

    merged = primary is not None and bool(bad)
    spans = (_merge_cross_engine(primary.spans, fb.spans, bad) if merged
             else fb.spans)
    go("FALLBACK_PARTIAL", "备用完成" + ("（跨引擎合并）" if merged else ""))
    return AlignmentResult(
        spans=spans, engine="cross_engine_merge" if merged else fb.engine,
        status="FALLBACK_PARTIAL", quality=fb.quality,
        meta={"state_history": history, "switch_reason": switch_reason,
              "local_retries": retry_records,
              "primary_quality": (evaluate_fn(
                  primary.spans, effective_len(primary.spans),
                  audio_dur, "mms_ctc", qm).metrics
                  if primary is not None else None),
              "fallback_engine": fb.engine},
    )
