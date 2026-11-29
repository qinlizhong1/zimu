"""--compose-only：变速音频复用、变体清理与时长记账。"""
import argparse
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from video_translator.app.main import _run_compose_only


def _setup(tmp_path: Path, translation: str, snapshot: str):
    data_dir = tmp_path / "data"
    (data_dir / "output").mkdir(parents=True)
    (data_dir / "tts").mkdir(parents=True)
    video = tmp_path / "input.mp4"
    video.write_bytes(b"x")
    (data_dir / "tts" / "edge_tts_0000.mp3").write_bytes(b"")
    (data_dir / "tts" / "edge_tts_0000_adj.mp3").write_bytes(b"")
    (data_dir / "output" / "input_zh.json").write_text(json.dumps([
        {"index": 1, "start": 0.0, "end": 5.0, "text": "Old", "translation": translation},
    ], ensure_ascii=False), encoding="utf-8")
    (data_dir / "output" / "input_original.json").write_text(
        json.dumps({"0": snapshot}, ensure_ascii=False), encoding="utf-8")
    return data_dir, video


def _args():
    return argparse.Namespace(
        srt=None, tts_speed_up_limit=1.25,
        subtitle_mode=None, remove_original_subs=None,
    )


def _patches():
    return [
        patch("video_translator.app.main._synthesize_changed",
              new_callable=AsyncMock, return_value=[]),
        patch("video_translator.services.pipeline_runner._compose_video",
              new_callable=AsyncMock),
    ]


class TestComposeOnlyReuse:
    @pytest.mark.asyncio
    async def test_reuses_adj_audio_and_honest_durations(self, tmp_path):
        """未改译文的段应复用 _adj 变速版；TTS/Ratio 列不得归零成假 SLOW。"""
        data_dir, video = _setup(tmp_path, translation="旧文", snapshot="旧文")
        patches = _patches()
        with patches[0] as synth, patches[1] as compose, \
             patch("video_translator.utils.ffmpeg_utils.extract_audio_duration",
                   side_effect=lambda p: 3.3 if "_adj" in str(p) else 4.4):
            await _run_compose_only(video, _args(), MagicMock(), data_dir)

        synth.assert_not_awaited()  # 译文未变不应重合成
        compose.assert_awaited_once()
        data = json.loads((data_dir / "output" / "input_zh.json").read_text(encoding="utf-8"))
        assert data[0]["tts_adjusted"] == 3.3  # 复用 _adj：探测值应为 3.3 而非 base 的 4.4
        assert data[0]["tts_duration"] == 3.3  # 复用段 duration 不再是 0.0

        summary = (data_dir / "output" / "汇总.txt").read_text(encoding="utf-8")
        assert "SLOW" not in summary
        assert "OK" in summary

    @pytest.mark.asyncio
    async def test_changed_segment_deletes_all_variants(self, tmp_path):
        """改写段重合成前应删除 base 与 _adj 两个变体，防旧 _adj 残留被复用。"""
        data_dir, video = _setup(tmp_path, translation="新文", snapshot="旧文")
        patches = _patches()
        with patches[0], patches[1]:
            await _run_compose_only(video, _args(), MagicMock(), data_dir)

        assert not (data_dir / "tts" / "edge_tts_0000.mp3").exists()
        assert not (data_dir / "tts" / "edge_tts_0000_adj.mp3").exists()
