# -*- coding: utf-8 -*-
"""任务状态扫描（清屏+刷新按钮的核心探测逻辑，纯函数）。"""
import json
from pathlib import Path

from app.core.workflow.task_status import scan_task_status


def mk(task: Path):
    (task / "output").mkdir(parents=True, exist_ok=True)
    return task / "output"


def write_zh(out: Path, translations, snapshot=None):
    rows = [
        {"index": i + 1, "start": float(i * 10), "end": float(i * 10 + 9),
         "text": f"en{i}", "translation": t, "tts_duration": 8.5}
        for i, t in enumerate(translations)]
    (out / "input_zh.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    snap = snapshot if snapshot is not None else translations
    (out / "input_original.json").write_text(
        json.dumps({str(i): t for i, t in enumerate(snap)}, ensure_ascii=False),
        encoding="utf-8")


def test_empty_task_all_not_started(tmp_path):
    st = scan_task_status(tmp_path)
    assert st["step1"]["done"] is False
    assert st["step2"]["pending"] == 0 and "未开始" in st["step2"]["detail"]
    assert st["step3"]["done"] is False


def test_step1_done_step2_synced(tmp_path):
    out = mk(tmp_path)
    (out / "input_zh.mp4").write_bytes(b"v")
    write_zh(out, ["你好", "世界"])
    st = scan_task_status(tmp_path)
    assert st["step1"]["done"] is True
    assert "input_zh.mp4" in st["step1"]["detail"]
    assert st["step2"]["pending"] == 0        # 译文与快照一致
    assert "已同步" in st["step2"]["detail"]
    assert st["step3"]["done"] is False


def test_step2_pending_changes_counted(tmp_path):
    out = mk(tmp_path)
    (out / "input_zh.mp4").write_bytes(b"v")
    write_zh(out, ["你好", "改动B", "改动C"], snapshot=["你好", "旧B", "旧C"])
    st = scan_task_status(tmp_path)
    assert st["step2"]["pending"] == 2
    assert "2 段" in st["step2"]["detail"]


def test_step2_dict_format_flagged(tmp_path):
    out = mk(tmp_path)
    (out / "input_zh.mp4").write_bytes(b"v")
    (out / "input_zh.json").write_text('{"0": "错误格式"}', encoding="utf-8")
    (out / "input_original.json").write_text("{}", encoding="utf-8")
    st = scan_task_status(tmp_path)
    assert "损坏" in st["step2"]["detail"] or "非分段列表" in st["step2"]["detail"]


def test_step3_done_and_staleness(tmp_path):
    out = mk(tmp_path)
    subs = tmp_path / "subs"
    subs.mkdir(parents=True)
    (out / "input_zh.mp4").write_bytes(b"v")
    final = subs / "input_final.mp4"
    final.write_bytes(b"f")
    st = scan_task_status(tmp_path)
    assert st["step3"]["done"] is True and not st["step3"]["stale"]

    # 配音成片比 final 新 → ③ 需重跑
    import os, time
    old = time.time() - 100
    os.utime(final, (old, old))
    st2 = scan_task_status(tmp_path)
    assert st2["step3"]["stale"] is True
    assert "重跑" in st2["step3"]["detail"]


def test_format_status_pending_uses_neutral_icon():
    """未完成状态用中性图标 ⬜，不得出现红叉 ❌（红叉只表示出错）。"""
    from app.core.workflow.task_status import format_status
    st = {"step1": {"done": False, "detail": "未开始"},
          "step2": {"done": False, "detail": "未开始", "pending": 0},
          "step3": {"done": False, "stale": False, "detail": "未开始"}}
    text = format_status(st)
    assert "⬜" in text
    assert "❌" not in text
    assert "✅" not in text          # 全未开始时不应有完成勾
