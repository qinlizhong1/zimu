"""步骤③：嵌入中文字幕（设计 §2 步骤③、计划 Task 5）。

任务目录内取 output/<stem>_zh.json（配音窗口+定稿译文）与最新 *_zh.mp4，
桥接切分 → SRT（re-parse 校验）→ 分辨率自适应烧录 → 输出验证 → 报告。
成片固定名落任务根 <stem>_final.mp4（重跑删旧不加后缀）；
srt 与报告落 subs/。
"""
import threading
from pathlib import Path

from app.core.errors import OperationCancelled
from app.core.media_probe import probe
from app.core.report_writer import write_report
from app.core.subtitle_segmenter import SegmentConfig, segment
from app.core.subtitle_writer import write_srt
from app.core.timeline_validator import Issue
from app.core.video_renderer import BurnStyle, burn, verify_output
from app.core.workflow.v2_runner import WorkflowCancelled, WorkflowError
from app.core.workflow.window_bridge import cues_from_windows, load_window_segments
from app.utils.config import load_config


def _newest(pattern: str, task_dir: Path, exclude: str = "_original") -> Path | None:
    hits = [p for p in (task_dir / "output").glob(pattern)
            if exclude not in p.name]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


CHAR_LINE_USABLE = 0.9  # 每行字幕最多占用的画面宽度比例


def _chars_per_line(width: int, height: int, font_ratio: float,
                    usable: float = CHAR_LINE_USABLE) -> int:
    """每行字数按画面宽自适应：可用宽 ÷ 字宽（字宽=短边×font_ratio，
    与 BurnStyle 字号公式一致）。竖屏 1080→18、横屏 1920→32。"""
    if width <= 0 or height <= 0 or font_ratio <= 0:
        return 18
    char_px = min(width, height) * font_ratio
    return max(1, min(40, int(width * usable / char_px)))


def _burn_style(cfg) -> BurnStyle:
    b = cfg.burn
    return BurnStyle(
        font=b.get("font", "Hiragino Sans GB"),
        font_width_ratio=b.get("font_size_ratio", 0.05),
        primary_color=b.get("primary_color", "&H00FFFFFF"),
        outline_color=b.get("outline_color", "&H00000000"),
        outline_width=b.get("outline_width", 2),
        margin_v=b.get("margin_v", 40))


def _map_progress(progress, lo: float, hi: float):
    if progress is None:
        return None

    def wrap(frac):
        progress(lo + (hi - lo) * max(0.0, min(1.0, float(frac))))

    return wrap


ALIGN_SHARE = 0.55  # 配音对齐占整体进度前 55%，烧录占后 45%


def run_embed(task_dir: Path, stem: str | None = None,
              progress=None, cancel: threading.Event | None = None) -> dict:
    """对任务目录执行步骤③。返回 {video, srt, report, cues, verify_errors}。"""
    task_dir = Path(task_dir)
    zh_json = _newest(f"{stem}_zh.json" if stem else "*_zh.json", task_dir)
    if zh_json is None:
        raise WorkflowError(
            f"{task_dir / 'output'} 下没有 *_zh.json——需先完成步骤②（下载翻译配音/润色重合成）")
    video = _newest(f"{stem}_zh.mp4" if stem else "*_zh.mp4", task_dir)
    if video is None:
        raise WorkflowError(
            f"{task_dir / 'output'} 下没有 *_zh.mp4——需先完成步骤②")
    stem_name = zh_json.name[: -len("_zh.json")]

    if cancel is not None and cancel.is_set():
        raise WorkflowCancelled("已取消")
    cfg = load_config()
    info = probe(video)
    seg_cfg = SegmentConfig(
        max_chars_per_line=_chars_per_line(
            info.width, info.height,
            cfg.burn.get("font_size_ratio", 0.05)),
        max_lines=cfg.segment.get("max_lines", 2),
        min_duration=cfg.segment.get("min_duration", 0.8),
        max_duration=cfg.segment.get("max_duration", 6.0),
        pause_break=cfg.segment.get("pause_break", 0.4))
    windows = load_window_segments(zh_json)

    # 配音强制对齐（方案A）：真实语音时间替换字符比例估算；
    # 不可用/单窗口失败时诚实回退比例估算并在报告披露
    use_align = bool(cfg.workflow.get("embed_forced_alignment", True))
    use_publish = bool(cfg.workflow.get("publish_materials", True))
    burn_hi = 0.92 if use_publish else 1.0
    alignment_meta: list[dict] = []
    if use_align:
        from app.core.workflow.dub_alignment import FALLBACK_ENGINE, SpanProvider
        try:
            with SpanProvider(video, task_dir / "tmp_align", cancel=cancel,
                              progress=_map_progress(progress, 0.0, ALIGN_SHARE)) as provider:
                provider.set_total(len(windows))
                cues, issues = cues_from_windows(
                    windows, info.container_duration, seg_cfg, span_fn=provider)
            alignment_meta = [m.__dict__ for m in provider.meta]
            fallback_issues = [
                Issue("ALIGN_WINDOW_FALLBACK", "warning", None,
                      f"段 {m['index']} 配音对齐失败（{m['reason']}），"
                      f"该段回退字符比例估算")
                for m in alignment_meta if m["engine"] == FALLBACK_ENGINE]
            issues = list(issues) + fallback_issues
        except (OperationCancelled, WorkflowCancelled):
            # 取消不是引擎故障：不得回退继续烧录
            raise WorkflowCancelled("已取消") from None
        except Exception as ex:  # noqa: BLE001 对齐整体不可用（如音频提取失败）
            cues, issues = cues_from_windows(windows, info.container_duration, seg_cfg)
            issues = [Issue("ALIGN_ENGINE_UNAVAILABLE", "warning", None,
                            f"配音强制对齐不可用，整体回退字符比例估算: {ex}")] + list(issues)
    else:
        cues, issues = cues_from_windows(windows, info.container_duration, seg_cfg)
    if not cues:
        raise WorkflowError("没有可用字幕段（译文全为空？）——请先在步骤②完成翻译")

    aligned_n = sum(1 for m in alignment_meta
                    if m["engine"] != "window_proportional_fallback")
    if alignment_meta and aligned_n == len(alignment_meta):
        timing_source = "mms_ctc"
        note = "段内字符时间为配音音频强制对齐事实时间；段边界为窗口事实时间"
    elif aligned_n:
        timing_source = "mixed_mms_ctc_window_proportional"
        note = (f"{aligned_n}/{len(alignment_meta)} 段为配音强制对齐时间，"
                "其余回退字符比例估算（见 issues）")
    else:
        timing_source = "tts_window"
        note = "段内字符时间按配音窗口比例分布"
        if not use_align:
            note += "（配置 embed_forced_alignment=false）"

    subs = task_dir / "subs"
    subs.mkdir(parents=True, exist_ok=True)
    srt_path = subs / f"{stem_name}_final.srt"
    srt_issues = write_srt(cues, srt_path, info.container_duration)

    # 成片固定名置于任务根（与 output 同层）；重跑删旧不加后缀，
    # 并清理旧版本的 subs/ 内成片
    out_video = task_dir / f"{stem_name}_final.mp4"
    if out_video.exists():
        out_video.unlink()
    legacy = subs / f"{stem_name}_final.mp4"
    if legacy.exists():
        legacy.unlink()
    out_video = burn(video, srt_path, out_video,
                     _burn_style(cfg), crf=cfg.burn.get("crf", 20),
                     progress=_map_progress(progress, ALIGN_SHARE, burn_hi),
                     cancel=cancel)
    verify_all = verify_output(out_video, info)
    verify_errors = [i for i in verify_all if i.severity == "error"]
    verify_warnings = [i for i in verify_all if i.severity != "error"]

    # 发布物料：60 标题 + 5 版总结 → 任务根 标题与总结.txt（失败不影响成片）
    publish = {"file": None, "titles": 0, "summaries": 0, "notes": []}
    if use_publish and cancel is not None and cancel.is_set():
        use_publish = False
        publish["notes"] = ["已取消，跳过发布物料"]
        issues.append(Issue("PUBLISH_MATERIALS_SKIPPED", "warning", None,
                            "已取消，跳过发布物料"))
    if use_publish:
        from app.core.workflow.title_summary import SEPARATOR, generate_publish_materials
        if progress is not None:
            progress(burn_hi)
        try:
            pub_path, pub_notes = generate_publish_materials(task_dir, zh_json, cancel)
            publish["notes"] = pub_notes
            if pub_path is not None:
                publish["file"] = pub_path.name
                lines = pub_path.read_text(encoding="utf-8").splitlines()
                publish["titles"] = next(
                    (i for i, ln in enumerate(lines) if ln.strip() == SEPARATOR), len(lines))
                publish["summaries"] = sum(1 for ln in lines if ln.strip() == SEPARATOR)
            else:
                issues.append(Issue(
                    "PUBLISH_MATERIALS_SKIPPED", "warning", None,
                    "；".join(pub_notes) or "标题总结未生成"))
        except Exception as ex:  # noqa: BLE001 物料失败不拖垮成片
            publish["notes"] = [f"标题总结生成异常: {ex}"]
            issues.append(Issue("PUBLISH_MATERIALS_SKIPPED", "warning", None,
                                f"标题总结生成异常: {ex}"))
        if publish["file"] and publish["notes"]:
            issues.append(Issue("PUBLISH_MATERIALS_PARTIAL", "warning", None,
                                "；".join(publish["notes"])))

    report_path = subs / f"{stem_name}_final_report.json"
    write_report(report_path, {
        "engine": "workflow_embed",
        "status": "done" if not verify_errors else "verify_failed",
        "timing_source": timing_source,
        "data_origin": "real",
        "calibration": cfg.quality_thresholds.calibration,
        "anomalies": [],
        "cue_count": len(cues),
        "segment_count": len(windows),
        "alignment_windows": alignment_meta,
        "publish": publish,
        "estimated_note": note,
        "issues": [{"code": i.code, "severity": i.severity,
                    "cue": i.cue_index, "message": i.message}
                   for i in issues + srt_issues],
        "verify_errors": [{"code": i.code, "message": i.message}
                          for i in verify_errors],
        "verify_warnings": [{"code": i.code, "message": i.message}
                            for i in verify_warnings],
    })
    return {"video": out_video, "srt": srt_path, "report": report_path,
            "cues": len(cues), "verify_errors": verify_errors,
            "verify_warnings": verify_warnings}
