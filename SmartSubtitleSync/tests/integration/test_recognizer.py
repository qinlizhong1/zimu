# -*- coding: utf-8 -*-
"""Task 14：faster-whisper 备用识别器（marker model）。"""
import subprocess
import threading

import pytest

from app.core.speech_recognizer import transcribe


def synth_chinese_wav(tmp_path, text):
    aiff = tmp_path / "t.aiff"
    wav = tmp_path / "t.wav"
    try:
        subprocess.run(["say", "-v", "Tingting", "-o", str(aiff), text],
                       check=True, capture_output=True, timeout=60)
    except Exception as e:
        pytest.skip(f"say/Tingting 不可用: {e}")
    subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ac", "1", "-ar", "16000",
                    str(wav)], check=True, capture_output=True)
    return wav


@pytest.mark.model
def test_transcribe_synthetic_chinese(tmp_path):
    wav = synth_chinese_wav(tmp_path, "大家好，今天介绍计算机缓存。")
    res = transcribe(wav)
    assert len(res.raw_text.strip()) > 0
    assert res.language == "zh"
    toks = [t for seg in res.segments for t in seg.tokens]
    assert toks, "word_timestamps=True 应产出 token 级时间"
    for t in toks:
        assert t.t0 <= t.t1
    assert any(t.t1 > t.t0 for t in toks)
    for seg in res.segments:
        assert seg.t0 <= seg.t1
    assert res.params["model_size"] == "small"
    assert res.params["word_timestamps"] is True
    assert res.elapsed > 0


@pytest.mark.model
def test_transcribe_cancel_before_load(tmp_path):
    from app.core.errors import OperationCancelled

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(OperationCancelled):
        transcribe(tmp_path / "nonexistent.wav", cancel=cancel)
