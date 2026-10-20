# -*- coding: utf-8 -*-
"""步骤③ CLI 薄壳：python scripts/embed_subtitles.py <task_dir> [--stem NAME]。

退出码：0 成功；2 缺前置产物（需先完成步骤②）；1 其他错误。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.workflow.embed import run_embed  # noqa: E402
from app.core.workflow.v2_runner import WorkflowError  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="嵌入中文字幕（工作流步骤③）")
    ap.add_argument("task_dir")
    ap.add_argument("--stem", default=None, help="视频名（多任务混放时消歧）")
    args = ap.parse_args()
    try:
        result = run_embed(Path(args.task_dir), stem=args.stem,
                           progress=lambda f: print(f"进度 {f * 100:.0f}%",
                                                    flush=True))
    except WorkflowError as ex:
        print(f"错误: {ex}", file=sys.stderr)
        return 2
    print(f"完成: {result['cues']} 条字幕")
    print(f"  字幕: {result['srt']}")
    print(f"  成片: {result['video']}")
    print(f"  报告: {result['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
