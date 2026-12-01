"""--no-review 旗标：CLI > v2 yaml（engines.deepseek.review）的组合逻辑。"""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from video_translator.app.main import _run_pipeline, build_parser


def test_no_review_flag_parsed(tmp_path):
    assert build_parser().parse_args(["--no-review", "-o", str(tmp_path)]).no_review is True


def test_review_flag_defaults_false(tmp_path):
    assert build_parser().parse_args(["-o", str(tmp_path)]).no_review is False


def _fake_settings(review: bool) -> MagicMock:
    s = MagicMock()
    s.engines.deepseek.review = review
    return s


@pytest.mark.asyncio
async def test_run_pipeline_combines_settings_and_flag(tmp_path, capsys):
    from video_translator.services import pipeline_runner

    async def fake_rfp(**kw):
        fake_rfp.captured = kw
        return tmp_path / "out.mp4"

    with patch.object(pipeline_runner, "run_full_pipeline", fake_rfp):
        await _run_pipeline(tmp_path / "v.mp4", _fake_settings(False), tmp_path)
        assert fake_rfp.captured["deepseek_review"] is False  # yaml 关

        await _run_pipeline(tmp_path / "v.mp4", _fake_settings(True), tmp_path,
                            no_review=True)
        assert fake_rfp.captured["deepseek_review"] is False  # CLI 旗标压过 yaml 开

        await _run_pipeline(tmp_path / "v.mp4", _fake_settings(True), tmp_path)
        assert fake_rfp.captured["deepseek_review"] is True   # 默认开
