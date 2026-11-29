# -*- coding: utf-8 -*-
"""CtcInferencer 离线优先加载（1361 假死根因：hub 检查挂死在 DNS 污染的 SYN_SENT）。"""
import sys
import types
from unittest.mock import MagicMock

import pytest

import app.core.ctc_aligner as ca


def _fakes():
    proc = MagicMock()
    proc.tokenizer.get_vocab.return_value = {f"t{i}": i for i in range(31)}
    model = MagicMock()
    model.config.pad_token_id = 0
    model.config.conv_stride = [2, 2, 2, 2, 2, 2, 5]  # 乘积 320 → fps=50 与配置一致
    model.config.sampling_rate = 16000
    return proc, model


def _patch_transformers(monkeypatch, proc, model, on_load=None):
    """用桩模块替换 sys.modules['transformers']（惰性真模块上改属性行为不稳）。"""
    calls = []

    def make(ret):
        def from_pretrained(name, **kw):
            calls.append(kw)
            if on_load is not None:
                on_load(kw)
            return ret
        m = MagicMock()
        m.from_pretrained = from_pretrained
        return m

    stub = types.ModuleType("transformers")
    stub.Wav2Vec2Processor = make(proc)
    stub.Wav2Vec2ForCTC = make(model)
    monkeypatch.setitem(sys.modules, "transformers", stub)
    return calls


def test_loads_local_files_only_by_default(monkeypatch):
    proc, model = _fakes()
    calls = _patch_transformers(monkeypatch, proc, model)
    ca.CtcInferencer()
    assert len(calls) == 2, "processor+model 各加载一次"
    assert all(kw.get("local_files_only") is True for kw in calls)
    assert model.eval.called


def test_falls_back_online_when_cache_missing(monkeypatch, caplog):
    proc, model = _fakes()

    def on_load(kw):
        if kw.get("local_files_only"):
            raise OSError("cache miss: snapshot 不存在")

    calls = _patch_transformers(monkeypatch, proc, model, on_load=on_load)
    with caplog.at_level("WARNING", logger="app.core.ctc_aligner"):
        ca.CtcInferencer()
    online = [kw for kw in calls if not kw.get("local_files_only")]
    assert len(online) == 2                       # processor+model 各一次联网重试
    assert any("本地缓存缺失" in r.message for r in caplog.records)
