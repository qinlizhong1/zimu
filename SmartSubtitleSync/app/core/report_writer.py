"""对齐报告生成器（spec §13）。

必填诚实性字段：calibration（校准三态）、data_origin（synthetic/real）。
缺失时拒绝写出——不得产出无校准状态说明的报告。
"""
import json
from pathlib import Path

from app.models.alignment import Anomaly

CATEGORIES = ("script_unmatched", "audio_extra", "suspected_asr_error", "unknown")

REQUIRED_KEYS = ("engine", "anomalies")


def four_category_anomalies(anomalies: list[Anomaly]) -> dict[str, list[dict]]:
    """四类分录；不认识或证据不足的类别归 unknown，不轻率归类。"""
    grouped: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for a in anomalies:
        entry = {
            "t_range": list(a.t_range) if a.t_range else None,
            "orig_range": list(a.orig_range) if a.orig_range else None,
            "context_before": a.context_before,
            "context_after": a.context_after,
            "engine": a.engine,
            "reason": a.reason,
            "evidence": a.evidence,
        }
        if a.category in grouped:
            grouped[a.category].append(entry)
        else:
            entry["original_category"] = a.category
            grouped["unknown"].append(entry)
    return grouped


def write_report(path: Path, sections: dict) -> None:
    for key in ("calibration", "data_origin"):
        if key not in sections:
            raise ValueError(f"报告缺少必填诚实性字段: {key}")
    for key in REQUIRED_KEYS:
        if key not in sections:
            raise ValueError(f"报告缺少必填字段: {key}")
    if sections["data_origin"] not in ("synthetic", "real"):
        raise ValueError(f"data_origin 非法: {sections['data_origin']}")
    if not isinstance(sections.get("anomalies"), dict):
        sections = dict(sections)
        sections["anomalies"] = four_category_anomalies(sections["anomalies"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(sections, indent=2, ensure_ascii=False),
                          encoding="utf-8")
