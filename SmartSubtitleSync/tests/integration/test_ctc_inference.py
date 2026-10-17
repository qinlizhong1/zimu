# -*- coding: utf-8 -*-
import subprocess
import threading

import numpy as np
import pytest

from app.core.ctc_aligner import CtcInferencer, load_mms_config


def make_sine_wav(tmp_path, seconds=3.0, freq=440):
    import soundfile as sf

    p = tmp_path / f"sine_{seconds}.wav"
    t = np.linspace(0, seconds, int(16000 * seconds), endpoint=False)
    sf.write(str(p), 0.3 * np.sin(2 * np.pi * freq * t).astype(np.float32), 16000)
    return p


@pytest.fixture(scope="module")
def inferencer():
    return CtcInferencer()


@pytest.mark.model
def test_mms_config_loadable():
    cfg = load_mms_config()
    assert cfg["model_name"] == "MahmoudAshraf/mms-300m-1130-forced-aligner"
    assert cfg["fps"] == 50.0
    assert cfg["vocab_size"] == 31


@pytest.mark.model
def test_fps_from_config_not_assumed(inferencer):
    assert 40 <= inferencer.fps <= 100
    assert inferencer.fps == load_mms_config()["fps"]


@pytest.mark.model
def test_memmap_shape_and_finiteness(tmp_path, inferencer):
    wav = make_sine_wav(tmp_path, seconds=3.0)
    meta = inferencer.logprobs_to_memmap(wav, tmp_path / "lp.bin",
                                         threading.Event())
    assert meta["vocab"] == load_mms_config()["vocab_size"]
    # conv 公式: frames = floor((samples-kernel)/stride)+1，与 3s*50=150 差 1 帧属正常
    assert abs(meta["frames"] - 3.0 * inferencer.fps) <= 1
    mm = np.memmap(tmp_path / "lp.bin", dtype=np.float32, mode="r",
                   shape=(meta["frames"], meta["vocab"]))
    assert np.isfinite(mm).all()
    # log_softmax 行和 ≈ 1（概率空间）
    row_sums = np.exp(mm[:50]).sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-3)


@pytest.mark.model
def test_overlap_dedup_frame_count(tmp_path, inferencer):
    # 分块+重叠的总帧数应与整段一致（允许 ±2 帧舍入）
    wav = make_sine_wav(tmp_path, seconds=3.2)
    whole = inferencer.logprobs_to_memmap(wav, tmp_path / "whole.bin",
                                          threading.Event())
    chunked = inferencer.logprobs_to_memmap(
        wav, tmp_path / "chunked.bin", threading.Event(),
        chunk_seconds=1.0, overlap_seconds=0.5)
    assert abs(chunked["frames"] - whole["frames"]) <= 2


@pytest.mark.model
def test_cancel_between_chunks(tmp_path, inferencer):
    from app.core.errors import OperationCancelled

    wav = make_sine_wav(tmp_path, seconds=3.2)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(OperationCancelled):
        inferencer.logprobs_to_memmap(wav, tmp_path / "x.bin", cancel,
                                      chunk_seconds=1.0)


@pytest.mark.model
def test_progress_monotonic(tmp_path, inferencer):
    wav = make_sine_wav(tmp_path, seconds=3.2)
    seen = []

    def cb(frac):
        seen.append(frac)

    inferencer.logprobs_to_memmap(wav, tmp_path / "p.bin", threading.Event(),
                                  chunk_seconds=1.0, progress=cb)
    assert seen and seen == sorted(seen) and seen[-1] == pytest.approx(1.0)
