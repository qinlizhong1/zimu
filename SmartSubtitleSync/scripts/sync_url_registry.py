# -*- coding: utf-8 -*-
"""把 URL.numbers（iWork 文档）中的 URL 同步进 URL.done.txt 去重清单。

用法: .venv/bin/python scripts/sync_url_registry.py
依赖: uv pip install numbers-parser（一次性/重同步时才需要）
规则: 扫全部表格单元格取 http(s) 链接 → 规范化（去 \\、截 &t）→
与现有 URL.done.txt 合并去重（已有行顺序保持在前）。
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.workflow.url_registry import normalize_url, registry_path  # noqa: E402

URL_RE = re.compile(r"https?://\S+")


def extract_from_numbers(numbers_path: Path) -> list[str]:
    from numbers_parser import Document

    doc = Document(str(numbers_path))
    urls = []
    for sheet in doc.sheets:
        for table in sheet.tables:
            for r in range(table.num_rows):
                for c in range(table.num_cols):
                    v = table.cell(r, c).value
                    if not v:
                        continue
                    for m in URL_RE.findall(str(v)):
                        urls.append(normalize_url(m))
    return urls


def main() -> int:
    root = registry_path().parent
    numbers = root / "URL.numbers"
    done = registry_path()
    if not numbers.exists():
        print(f"未找到 {numbers}，无需同步", file=sys.stderr)
        return 0
    existing = set()
    if done.exists():
        existing = {line.strip() for line in
                    done.read_text(encoding="utf-8").splitlines() if line.strip()}
    fresh = []
    for u in extract_from_numbers(numbers):
        if u not in existing:
            existing.add(u)
            fresh.append(u)
    if not fresh:
        print(f"无新增（现有 {len(existing)} 条）")
        return 0
    with done.open("a", encoding="utf-8") as f:
        f.write("\n".join(fresh) + "\n")
    print(f"同步 {len(fresh)} 条新 URL → {done}（合计 {len(existing)} 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
