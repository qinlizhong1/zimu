# -*- coding: utf-8 -*-
"""URL 去重注册表（步骤①前置检查，URL.numbers 一行一 URL）。"""
import json

import pytest

from app.core.workflow import url_registry as ur
from app.core.workflow.url_registry import normalize_url, record_url, url_exists


def test_normalize_strips_backslashes():
    assert normalize_url("https://x.com/a\\&b=1") == "https://x.com/a&b=1"


def test_normalize_truncates_at_first_amp_t():
    assert normalize_url("https://x.com/v?p=1&t=30s&x=2") == "https://x.com/v?p=1"


def test_normalize_backslash_escaped_t():
    # 终端粘贴常见：先去 \ 才露出 &t
    assert normalize_url("https://x.com/v\\&t=30") == "https://x.com/v"


def test_normalize_keeps_question_t():
    # 用户规则：只处理 &t，?t= 不截断
    assert normalize_url("https://x.com/v?t=30") == "https://x.com/v?t=30"


def test_normalize_no_t_unchanged():
    assert normalize_url("https://x.com/v?p=1") == "https://x.com/v?p=1"


def test_normalize_keeps_other_t_prefixed_params():
    # "&t" 过宽截断会把 &title/&tab 误切：只认时间戳参数 "&t="
    assert normalize_url("https://x.com/v&title=hello&tab=1") == \
        "https://x.com/v&title=hello&tab=1"


def test_exists_no_file_false(tmp_path):
    assert url_exists("https://x.com/a", tmp_path / "URL.numbers") is False


def test_exists_match_with_dirty_lines(tmp_path):
    p = tmp_path / "URL.numbers"
    p.write_text("https://y.com/other\nhttps://x.com/v\\&t=99\n", encoding="utf-8")
    assert url_exists("https://x.com/v&t=1", p) is True   # 双方都规范化后命中
    assert url_exists("https://x.com/new", p) is False


def test_record_writes_normalized(tmp_path):
    p = tmp_path / "URL.numbers"
    record_url("https://x.com/v\\&t=30", p)
    record_url("https://z.com/w", p)
    lines = p.read_text(encoding="utf-8").splitlines()
    assert lines == ["https://x.com/v", "https://z.com/w"]


def test_record_creates_parent(tmp_path):
    p = tmp_path / "sub" / "URL.numbers"
    record_url("https://a.com", p)
    assert p.exists()
