"""URL 去重注册表（步骤①前置检查）。

URL.done.txt 位于仓库根（PROJECT_ROOT.parent），一行一个规范化 URL。
规范化：先删除所有 "\\"（终端粘贴转义），再从第一个 "&t=" 截断
（时间戳参数；"?t=" 与 "&title=" 等其它 &t 前缀参数不受影响）。
对比双方都规范化。记录时机=步骤①成功之后（失败可自然重试）。
"""
from pathlib import Path

from app.utils.paths import PROJECT_ROOT


def normalize_url(url: str) -> str:
    s = str(url).replace("\\", "")
    return s.split("&t=", 1)[0]


def registry_path() -> Path:
    # 纯文本清单（URL.numbers 是 iWork 二进制文档，不可程序追加；
    # 由 scripts/sync_url_registry.py 一次性/手动同步）
    return PROJECT_ROOT.parent / "URL.done.txt"


def url_exists(url: str, path: Path | None = None) -> bool:
    p = path or registry_path()
    if not p.exists():
        return False
    n = normalize_url(url)
    return any(normalize_url(line.strip()) == n
               for line in p.read_text(encoding="utf-8").splitlines()
               if line.strip())


def record_url(url: str, path: Path | None = None) -> None:
    p = path or registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(normalize_url(url) + "\n")
