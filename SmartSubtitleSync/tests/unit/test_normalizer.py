# -*- coding: utf-8 -*-
import pytest

from app.core.script_normalizer import (
    ScriptDecodeError,
    load_script,
    normalize,
    slice_original,
)


def test_bom_script(tmp_path):
    p = tmp_path / "s.txt"
    p.write_bytes("﻿大家好。".encode("utf-8"))
    assert load_script(p) == "大家好。"


def test_invalid_encoding_raises(tmp_path):
    p = tmp_path / "s.txt"
    p.write_bytes(b"\xff\xfe\x00G")
    with pytest.raises(ScriptDecodeError, match="UTF-8"):
        load_script(p)


def test_fullwidth_and_blank_lines():
    res = normalize("ＡＰＩ ３.５ＧＢ\n\n\n  缓存，\t穿透。")
    assert res.normalized == "API 3.5GB 缓存，穿透。"
    assert all(u.kind in ("one_to_one", "many_to_one") for u in res.units)


def test_roundtrip_slice():
    # slice_original 返回原文切片（字幕显示用原文），非规范化字符；
    # 全角字母在规范化层变半角，但原文切片必须保持原样
    res = normalize("大家ＡＰＩ好，世界。")
    for u in res.units:
        assert slice_original(res, u.next_start, u.next_end) == \
            res.original[u.orig_start:u.orig_end]
        assert res.original[u.orig_start:u.orig_end].strip("﻿ \n\t") != ""
    assert "API" in normalize("ＡＰＩ").normalized  # 规范化层确实转半角


def test_empty_script():
    res = normalize("   \n\n ")
    assert res.normalized == "" and res.units == []


def test_mixed_and_digits():
    res = normalize("用 GPU 加速，大约 100 毫秒，3.5 GB。")
    assert "GPU" in res.normalized and "100 毫秒" in res.normalized


def test_removed_whitespace_traceable():
    res = normalize("好  世界\n\n再见")
    assert res.normalized == "好 世界 再见"
    # 语义：每段连续空白保留 1 个间隔字符，其余进入 removed
    assert len(res.removed) == 2
    assert all(r.reason in ("whitespace", "space_adjacent_punct", "control", "bom")
               for r in res.removed)


def test_original_preserved_verbatim():
    original = "ＡＰＩ　缓存\n\n３.５"
    res = normalize(original)
    assert res.original == original


def test_index_mapping_positions():
    res = normalize("大家好")
    assert res.normalized == "大家好"
    assert len(res.units) == 3
    for i, u in enumerate(res.units):
        assert u.orig_start == i and u.orig_end == i + 1
        assert u.next_start == i and u.next_end == i + 1
