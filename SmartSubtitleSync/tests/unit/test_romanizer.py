# -*- coding: utf-8 -*-
from app.core.romanizer import build_chain, romanize
from app.core.script_normalizer import normalize


def test_chinese_one_to_one():
    norm = normalize("大家好")
    rom = romanize(norm)
    zh = [u for u in rom.units if norm.normalized[u.orig_start:u.orig_end] == "大"]
    assert zh and zh[0].kind == "one_to_one"
    assert zh[0].next_end - zh[0].next_start == 1


def test_english_word_one_to_many():
    norm = normalize("用 GPU 加速")
    rom = romanize(norm)
    u = next(u for u in rom.units
             if norm.normalized[u.orig_start:u.orig_end].startswith("GPU"))
    assert u.kind == "one_to_many"
    assert u.next_end - u.next_start >= 2  # 字母级 token


def test_punct_unmappable_traceable():
    norm = normalize("好，世界。")
    rom = romanize(norm)
    punct_units = [u for u in rom.units
                   if norm.normalized[u.orig_start:u.orig_end] in "，。"]
    assert punct_units and all(u.kind == "unmappable" for u in punct_units)


def test_tokens_cover_normalized():
    norm = normalize("缓存穿透 cache 100 毫秒")
    rom = romanize(norm)
    covered = sum(u.next_end - u.next_start for u in rom.units
                  if u.kind != "unmappable")
    assert covered == len(rom.tokens)
    assert 0 < covered <= len(rom.tokens)


def test_unmappable_marked():
    norm = normalize("①②③")  # uroman 可能转数字或空，两种都显式记录
    rom = romanize(norm)
    assert len(rom.units) == 3
    assert all(u.kind in ("unmappable", "one_to_one") for u in rom.units)


def test_chinese_token_is_syllable():
    norm = normalize("大")
    rom = romanize(norm)
    assert rom.tokens == ["da"]


def test_build_chain_composes():
    norm, rom = build_chain("用 GPU 加速。")
    assert norm.normalized == "用 GPU 加速。"
    assert any(u.kind == "one_to_many" for u in rom.units)
    assert all(u.kind in ("one_to_one", "one_to_many", "unmappable")
               for u in rom.units)


def test_spaces_produce_no_tokens():
    norm = normalize("缓存 穿透")
    rom = romanize(norm)
    assert all(t.strip() for t in rom.tokens)
    assert len([t for t in rom.tokens if t]) >= 2
