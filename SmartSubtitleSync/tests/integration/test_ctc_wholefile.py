# -*- coding: utf-8 -*-
import subprocess
import threading

import pytest

from app.core.ctc_aligner import decide_route, estimate_dp_memory


def test_estimate_dp_memory_uses_measured_formula():
    # 实测公式（resources/mms_verification.md）: states × min(8000, frames) × 4B
    assert estimate_dp_memory(n_states=1000, n_frames=3000) == 1000 * 3000 * 4
    assert estimate_dp_memory(n_states=1000, n_frames=50000) == 1000 * 8000 * 4


def test_decide_route_uses_memory_not_minutes():
    # 依据内存数字而非音频分钟数分流
    assert decide_route(n_states=100, n_frames=30000, avail_bytes=4 << 30) == "whole"
    # states×8000×4B = 640MB > 100MB 预算 → anchored
    assert decide_route(n_states=20000, n_frames=180000, avail_bytes=100 << 20) == "anchored"


def test_decide_route_default_uses_psutil_budget():
    # 不传 avail 时用 psutil 可用内存 × 预算比例，1 小时音频应走整段
    assert decide_route(n_states=13442, n_frames=180000) == "whole"


@pytest.mark.model
def test_whole_align_synthetic_speech(tmp_path):
    import soundfile as sf

    from app.core.ctc_aligner import align_mms
    from app.core.romanizer import build_chain

    aiff = tmp_path / "t.aiff"
    wav = tmp_path / "t.wav"
    text = "大家好，今天介绍计算机缓存。"
    try:
        subprocess.run(["say", "-v", "Tingting", "-o", str(aiff), text],
                       check=True, capture_output=True, timeout=60)
    except Exception as e:
        pytest.skip(f"say/Tingting 不可用: {e}")
    subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ac", "1", "-ar", "16000",
                    str(wav)], check=True, capture_output=True)
    info = sf.info(str(wav))
    audio_dur = info.frames / info.samplerate

    chain = build_chain(text)
    result = align_mms(wav, chain, threading.Event())
    aligned = [s for s in result.spans if s.t0 is not None and not s.needs_review]
    # 12 个汉字：合成 TTS 语音下至少一半拿到时间戳（宽松下限）
    assert len(aligned) >= 6, f"仅 {len(aligned)} 个字符对齐: {result.meta}"
    ts = [s.t0 for s in aligned]
    assert ts == sorted(ts)  # 单调
    assert all(0 <= s.t0 < s.t1 <= audio_dur + 0.1 for s in aligned)
    assert result.engine == "mms_ctc"
    assert result.quality["ratio_coverage"] > 0
    # 全部时间来自模型（非插值）
    assert all(not s.estimated for s in result.spans)


@pytest.mark.model
def test_align_mms_cancel(tmp_path):
    from app.core.ctc_aligner import align_mms
    from app.core.errors import OperationCancelled
    from app.core.romanizer import build_chain
    import numpy as np
    import soundfile as sf

    t = np.linspace(0, 2, 32000, endpoint=False)
    wav = tmp_path / "c.wav"
    sf.write(str(wav), (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32), 16000)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(OperationCancelled):
        align_mms(wav, build_chain("大家好"), cancel)
