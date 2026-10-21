"""步骤③：嵌入中文字幕（设计 §2 步骤③、计划 Task 5）。

任务目录内取 output/<stem>_zh.json（配音窗口+定稿译文）与最新 *_zh.mp4，
桥接切分 → SRT（re-parse 校验）→ 分辨率自适应烧录 → 输出验证 → 报告。
成片固定名落任务根 <stem>_final.mp4（重跑删旧不加后缀）；
srt 与报告落 subs/。
"""
import threading
from pathlib import Path

from app.core.media_probe import probe
from app.core.report_writer import write_report
from app.core.subtitle_segmenter import SegmentConfig, segment
from app.core.subtitle_writer import write_srt
from app.core.timeline_validator import Issue
from app.core.video_renderer import BurnStyle, burn, verify_output
from app.core.workflow.v2_runner import WorkflowError
from app.core.workflow.window_bridge import cues_from_windows, load_window_segments
from app.utils.config import load_config


def _newest(pattern: str, task_dir: Path, exclude: str = "_original") -> Path | None:
    hits = [p for p in (task_dir / "output").glob(pattern)
            if exclude not in p.name]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def _burn_style(cfg) -> BurnStyle:
    b = cfg.burn
    return BurnStyle(
        font=b.get("font", "Hiragino Sans GB"),
        font_width_ratio=b.get("font_size_ratio", 0.05),
        primary_color=b.get("primary_color", "&H00FFFFFF"),
        outline_color=b.get("outline_color", "&H00000000"),
        outline_width=b.get("outline_width", 2),
        margin_v=b.get("margin_v", 40))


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
        raise WorkflowError("已取消")
    cfg = load_config()
    info = probe(video)
    seg_cfg = SegmentConfig(
        max_chars_per_line=cfg.segment.get("max_chars_per_line", 18),
        max_lines=cfg.segment.get("max_lines", 2),
        min_duration=cfg.segment.get("min_duration", 0.8),
        max_duration=cfg.segment.get("max_duration", 6.0),
        pause_break=cfg.segment.get("pause_break", 0.4))
    windows = load_window_segments(zh_json)
    cues, issues = cues_from_windows(windows, info.container_duration, seg_cfg)
    if not cues:
        raise WorkflowError("没有可用字幕段（译文全为空？）——请先在步骤②完成翻译")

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
                     progress=progress, cancel=cancel)
    verify_errors = [i for i in verify_output(out_video, info)
                     if i.severity == "error"]

    report_path = subs / f"{stem_name}_final_report.json"
    write_report(report_path, {
        "engine": "workflow_embed",
        "status": "done" if not verify_errors else "verify_failed",
        "timing_source": "tts_window",
        "data_origin": "real",
        "calibration": cfg.quality_thresholds.calibration,
        "anomalies": [],
        "cue_count": len(cues),
        "segment_count": len(windows),
        "estimated_note": "段内字符时间按配音窗口比例分布"
                          "（window-char-proportional）；段边界为窗口事实时间",
        "issues": [{"code": i.code, "severity": i.severity,
                    "cue": i.cue_index, "message": i.message}
                   for i in issues + srt_issues],
        "verify_errors": [{"code": i.code, "message": i.message}
                          for i in verify_errors],
    })
    return {"video": out_video, "srt": srt_path, "report": report_path,
            "cues": len(cues), "verify_errors": verify_errors}
