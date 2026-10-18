# -*- coding: utf-8 -*-
"""真实测试报告生成（spec §14.4 全表字段，禁止手改数值）。

跑合成样例集 → tests/reports/<date>_report.json + .md。
每样例实测：引擎/状态/覆盖率/needs_review 比例/耗时/psutil RSS 峰值；
聚合：MMS 成功率/自动降级率/备用成功率。data_origin="synthetic"。
"""
import json
import sys
import threading
import time
from datetime import date
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.video_renderer import check_env  # noqa: E402
from tests.conftest import generate_synth_pair, run_task  # noqa: E402

SAMPLES = [
    ("normal", "大家好，今天介绍计算机缓存。缓存是高速数据存储层，能显著提升读取速度。"),
    ("digits_mixed", "服务器配置了三点五 GB 内存，每秒处理两千次请求。"),
    ("repetition", "缓存很重要。缓存很重要。缓存真的很重要。"),
]


class _PeakSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.05)

    def stop(self):
        self._halt.set()
        self.join()


def main() -> int:
    import tempfile

    reports_dir = Path(__file__).resolve().parents[1] / "tests" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    env = check_env()
    burn_env = "ok" if env.ok else "broken: " + ",".join(
        i.name for i in env.failures)

    rows = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name, text in SAMPLES:
            workdir = td / name
            workdir.mkdir()
            try:
                video, script = generate_synth_pair(workdir, text)
            except Exception as ex:
                rows.append({"sample": name, "error": f"合成失败: {ex}",
                             "status": "skipped"})
                continue
            sampler = _PeakSampler()
            t0 = time.monotonic()
            sampler.start()
            try:
                res = run_task(video, script, workdir / "out")
                report_path = res.outputs.get("report")
                report = (json.loads(Path(report_path).read_text("utf-8"))
                          if report_path else {})
            except Exception as ex:
                res, report = None, {"error": str(ex)}
            elapsed = time.monotonic() - t0
            sampler.stop()
            q = report.get("quality", {})
            rows.append({
                "sample": name,
                "engine": report.get("engine"),
                "status": (res.stage.value if res else "exception"),
                "ok": bool(res and res.ok),
                "ratio_coverage": q.get("ratio_coverage"),
                "ratio_needs_review": q.get("ratio_needs_review"),
                "elapsed_s": round(elapsed, 2),
                "peak_rss_mb": round(sampler.peak / 1e6, 1),
                "message": (res.message if res else report.get("error", ""))[:120],
            })
            print(f"{name}: {rows[-1]}", flush=True)

    ran = [r for r in rows if "error" not in r]
    mms_attempts = ran
    mms_ok = [r for r in ran if r.get("engine") == "mms_ctc"]  # 主引擎结果保留
    degraded = [r for r in ran if r.get("engine") in
                ("whisper_dp", "cross_engine_merge")]
    backup_ok = [r for r in degraded if r.get("status") != "TASK_FAILED"]

    def rate(num, den):
        return round(len(num) / len(den), 3) if den else None

    summary = {
        "date": str(date.today()),
        "data_origin": "synthetic",
        "burn_env": burn_env,
        "mms_align_retained_rate": rate(mms_ok, mms_attempts),
        "auto_degrade_rate": rate(degraded, ran),
        "backup_success_rate": rate(backup_ok, degraded),
        "task_ok_rate": rate([r for r in ran if r["ok"]], ran),
        "note": "合成数据（say TTS）不能证明真实语音对齐精度；"
                "burn_env=broken 时任务在烧录阶段如实失败（SRT/报告保留），"
                "task_ok_rate 受烧录环境拖累；mms_align_retained_rate 度量"
                "主引擎对齐结果保留（未降级）比例",
        "samples": rows,
        "metrics_definition": "spec §14.4：覆盖率/未匹配/review/静音/跳跃/空洞/"
                              "MMS 成功率/降级率/备用成功率/峰值内存/耗时",
    }
    stem = reports_dir / f"{date.today()}_report"
    stem.with_suffix(".json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md = ["# 测试报告（合成数据）", "",
          f"- 日期: {summary['date']}  data_origin: synthetic",
          f"- 烧录环境: {burn_env}",
          f"- MMS 对齐保留率: {summary['mms_align_retained_rate']}  "
          f"自动降级率: {summary['auto_degrade_rate']}  "
          f"备用成功率: {summary['backup_success_rate']}  "
          f"任务完成率(受烧录环境影响): {summary['task_ok_rate']}", "",
          "| 样例 | 引擎 | 状态 | 覆盖率 | review 比 | 耗时(s) | 峰值RSS(MB) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {sample} | {engine} | {status} | {ratio_coverage} | "
                  "{ratio_needs_review} | {elapsed_s} | {peak_rss_mb} |".format(
                      **{k: r.get(k) for k in
                         ("sample", "engine", "status", "ratio_coverage",
                          "ratio_needs_review", "elapsed_s", "peak_rss_mb")}))
    md += ["", "> " + summary["note"]]
    stem.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n报告: {stem}.json / {stem}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
