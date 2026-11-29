"""任务状态扫描（只读探测，供工作台「清屏并刷新」按钮与步骤完成回调）。

判定信号与 v2/编排层契约一致：
- ① output/*_zh.mp4 存在即完成
- ② output/input_zh.json（分段列表）各段 translation 对比快照
  output/input_original.json（{0基index: 旧译文}）——差异数=待重配音段数；
  非列表格式标记损坏
- ③ subs/*_final.mp4 存在即完成；若比最新 *_zh.mp4 旧则提示需重跑
"""
import json
from pathlib import Path


def _newest(pattern: str, base: Path) -> Path | None:
    hits = list(base.glob(pattern))
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def scan_task_status(task_dir: Path) -> dict:
    task_dir = Path(task_dir)
    out = task_dir / "output"
    subs = task_dir / "subs"

    # ---- ① ----
    zh_video = _newest("*_zh.mp4", out) if out.exists() else None
    step1 = {"done": zh_video is not None,
             "detail": zh_video.name if zh_video else "未开始"}

    # ---- ② ----
    pending, step2_detail = 0, "未开始（无 input_zh.json）"
    zh_json = out / "input_zh.json"
    if zh_json.exists():
        try:
            rows = json.loads(zh_json.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                step2_detail = "⚠️ input_zh.json 已损坏（非分段列表），需恢复"
            else:
                snap_path = out / "input_original.json"
                snap = json.loads(snap_path.read_text(encoding="utf-8")) \
                    if snap_path.exists() else {}
                pending = sum(
                    1 for r in rows
                    if snap.get(str(int(r.get("index", 0)) - 1))
                    != (r.get("translation") or ""))
                step2_detail = (f"已同步（{len(rows)} 段）" if pending == 0
                                else f"⚠️ 有 {pending} 段译文改动未重配音")
        except (json.JSONDecodeError, OSError, ValueError) as ex:
            step2_detail = f"⚠️ input_zh.json 读取失败: {ex}"
    step2 = {"pending": pending, "detail": step2_detail}

    # ---- ③ ----（成片在任务根；兼容旧版 subs/ 位置）
    candidates = []
    for base in (task_dir, subs):
        if base.exists():
            hit = _newest("*_final.mp4", base)
            if hit is not None:
                candidates.append(hit)
    final = max(candidates, key=lambda p: p.stat().st_mtime) \
        if candidates else None
    stale = False
    step3_detail = final.name if final else "未开始"
    if final is not None and zh_video is not None:
        if final.stat().st_mtime < zh_video.stat().st_mtime:
            stale = True
            step3_detail = f"⚠️ {final.name} 比配音成片旧，需重跑③"
    step3 = {"done": final is not None, "stale": stale, "detail": step3_detail}

    return {"step1": step1, "step2": step2, "step3": step3}


def format_status(st: dict) -> str:
    """渲染为工作台状态区文本。未完成用中性图标 ⬜——红叉 ❌ 只应表示出错。"""
    def icon(done, warn=False):
        return "⚠️" if warn else ("✅" if done else "⬜")
    s2_warn = "⚠️" in st["step2"]["detail"]
    s2_done = not st["step2"]["detail"].startswith("未开始")
    s3_warn = st["step3"].get("stale")
    return (f"① {icon(st['step1']['done'])} {st['step1']['detail']}\n"
            f"② {icon(s2_done, s2_warn)} {st['step2']['detail']}\n"
            f"③ {icon(st['step3']['done'], s3_warn)} {st['step3']['detail']}")
