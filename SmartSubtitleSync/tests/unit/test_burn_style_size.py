# -*- coding: utf-8 -*-
"""字号锚定短边（方案1）：横竖屏物理字号一致。纯单测，无 ffmpeg。"""
import pytest

from app.core.video_renderer import BurnStyle


def rendered_px(style: BurnStyle, w: int, h: int) -> float:
    """ass FontSize 换算回渲染像素（PlayResY=288）。"""
    return style.ass_font_size(w, h) * h / 288


def test_landscape_and_portrait_same_physical_size():
    st = BurnStyle(font_width_ratio=0.05)
    # 同短边 1080：横竖屏渲染像素都 ≈ 54px（ASS FontSize 整数量化，容差 ±2px）
    assert abs(rendered_px(st, 1080, 1920) - 54) <= 2
    assert abs(rendered_px(st, 1920, 1080) - 54) <= 2


def test_landscape_no_longer_oversized():
    st = BurnStyle(font_width_ratio=0.05)
    # 横屏字符高 ≤ 画面高的 5.5%（旧宽锚定为 8.9%）
    assert rendered_px(st, 1920, 1080) / 1080 <= 0.055


def test_portrait_unchanged():
    # 竖屏短边=宽，行为与旧公式一致（54px）
    st = BurnStyle(font_width_ratio=0.05)
    assert st.ass_font_size(1080, 1920) == round(0.05 * 1080 * 288 / 1920)


def test_square_and_odd_sizes():
    st = BurnStyle(font_width_ratio=0.05)
    # 任意比例：始终等于短边的 5%（FontSize 整数量化容差 ±2px）
    assert abs(rendered_px(st, 1000, 1000) - 50) <= 2
    assert abs(rendered_px(st, 2560, 1440) - 72) <= 2
    assert abs(rendered_px(st, 1440, 2560) - 72) <= 2


def test_invalid_dimensions_guard():
    st = BurnStyle()
    assert st.ass_font_size(0, 1080) == 24
    assert st.ass_font_size(1920, -1) == 24


def test_chars_per_line_adapts_to_orientation():
    from app.core.workflow.embed import _chars_per_line
    # 竖屏 1080 宽：0.9×1080/54 = 18（与旧固定值一致，行为不变）
    assert _chars_per_line(1080, 1920, 0.05) == 18
    # 横屏 1920 宽：0.9×1920/54 = 32
    assert _chars_per_line(1920, 1080, 0.05) == 32
    # 2K 横屏：0.9×2560/72 = 32
    assert _chars_per_line(2560, 1440, 0.05) == 32


def test_chars_per_line_guards():
    from app.core.workflow.embed import _chars_per_line
    assert _chars_per_line(0, 1080, 0.05) == 18      # 非法尺寸回退
    assert _chars_per_line(1920, 1080, 0) == 18      # 非法字号回退
    assert _chars_per_line(100000, 100, 0.05) == 40  # 超宽封顶
    assert _chars_per_line(200, 200, 0.5) == 1       # 极小可用宽下限
