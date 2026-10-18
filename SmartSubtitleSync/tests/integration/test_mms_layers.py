import pytest


@pytest.mark.model
def test_l1_through_l4():
    from scripts import verify_mms as v

    # facebook/mms-cslr-common 已实测 401 不可用（记录于 mms_verification.md），
    # l1_select 依序降级到可用 checkpoint
    name, bundle, report = v.l1_select()
    assert name in v.MODEL_CANDIDATES
    assert any("OK" in s for s in report.values()), report

    r2 = v.l2_inference(bundle)
    assert r2["logits_finite"]
    assert 40 <= r2["fps_derived"] <= 100  # wav2vec2 典型 50fps，异常即失败

    r3 = v.l3_token_compat(bundle, {
        "chinese": "大家好今天介绍计算机缓存",
        "abbr": "CPU GPU",
        "digits": "3.5 GB 2024",
        "mixed": "使用 GPU 加速",
        "term": "Redis 缓存穿透",
        "unit": "100 毫秒",
    })
    assert all(x["all_in_vocab"] for x in r3.values()), r3


@pytest.mark.model
def test_l4_pipeline_on_synth_speech(tmp_path):
    import subprocess

    from scripts import verify_mms as v

    _, bundle, _ = v.l1_select()
    aiff = tmp_path / "t.aiff"
    wav = tmp_path / "t.wav"
    text = "大家好，今天介绍计算机缓存。"
    try:
        subprocess.run(["say", "-v", "Tingting", "-o", str(aiff), text],
                       check=True, capture_output=True, timeout=60)
    except Exception as e:
        pytest.skip(f"系统 say/Tingting 不可用，L4 语音链路无法验证: {e}")
    subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ac", "1", "-ar", "16000", str(wav)],
                   check=True, capture_output=True)
    r4 = v.l4_pipeline(bundle, wav, [text])
    assert r4["fps_match"], r4
    assert r4["segments_in_range"], r4
    assert len(r4["segment_times_and_conf"]) == 1
    t0, t1, _conf = r4["segment_times_and_conf"][0]
    assert 0.0 <= t0 < t1
    assert t1 >= 1.0, f"段落坍缩: {t0}~{t1}s，语音应覆盖约 3.4s 音频的大部分"
