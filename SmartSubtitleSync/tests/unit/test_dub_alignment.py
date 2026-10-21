# -*- coding: utf-8 -*-
"""配音强制对齐（方案A）：SpanProvider 分层回退 + 时间平移/夹取。"""
import threading
from pathlib import Path

import pytest

from app.core.errors import OperationCancelled
from app.core.romanizer import build_chain
from app.core.workflow.dub_alignment import FALLBACK_ENGINE, SpanProvider
from app.core.workflow.window_bridge import WindowSegment
from app.models.alignment import AlignmentResult, CharSpan


def fake_result(text: str, t0: float = 0.5, dt: float = 0.3) -> AlignmentResult:
    """构造与 build_chain(text) 规范化一一对应的假对齐 spans。"""
    norm, _ = build_chain(text)
    spans = []
    for i in range(len(norm.normalized)):
        o0, o1 = norm.orig_range_of(i, i + 1)
        spans.append(CharSpan(orig_start=o0, orig_end=o1,
                              t0=t0 + i * dt, t1=t0 + (i + 1) * dt,
                              method="mms_ctc", estimated=False))
    return AlignmentResult(spans=spans, engine="mms_ctc", status="PRIMARY_OK")


def make_provider(tmp_path, align_fn, text="你好世界", t0=10.0, t1=20.0,
                  cancel=None):
    win = WindowSegment(1, t0, t1, text)
    slices = []

    def fake_extract(video, out):
        out.write_bytes(b"RIFF")
        return out

    def fake_slice(w):
        slices.append(w.index)
        return tmp_path / f"win_{w.index}.wav"

    prov = SpanProvider(video=tmp_path / "v.mp4", tmp_base=tmp_path / "tmp",
                        cancel=cancel, align_fn=align_fn,
                        extract_fn=fake_extract, slice_fn=fake_slice)
    return prov, win, slices


def test_aligned_spans_shifted_clamped_and_honest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        prov, win, _ = make_provider(tmp, lambda w, ch, c, p: fake_result(win.text))
        with prov:
            norm, spans = prov(win)
        # 时间 = 窗口内局部时间 + t0，且不越出 [t0, t1]
        assert spans[0].t0 == pytest.approx(10.5)
        assert all(win.t0 <= s.t0 <= win.t1 for s in spans)
        assert all(not s.estimated for s in spans)          # 事实时间
        assert all(s.estimate_strategy is None for s in spans)
        assert prov.meta[0].engine == "mms_ctc"
        assert prov.meta[0].index == 1


def test_single_window_failure_falls_back_proportional():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        calls = {"n": 0}

        def flaky(w, ch, c, p):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("dp 失败")
            return fake_result("第一段文本")

        prov1 = SpanProvider(video=tmp / "v.mp4", tmp_base=tmp / "t1",
                             align_fn=flaky,
                             extract_fn=lambda v, o: (o.write_bytes(b"x"), o)[1],
                             slice_fn=lambda w: tmp / f"w{w.index}.wav")
        w1 = WindowSegment(1, 0.0, 5.0, "第一段文本")
        w2 = WindowSegment(2, 5.0, 10.0, "第二段文本")
        with prov1:
            _, s1 = prov1(w1)
            _, s2 = prov1(w2)
        assert s1[0].method == "mms_ctc"
        assert all(s.estimated for s in s2)                  # 比例回退
        assert s2[0].estimate_strategy == "window-char-proportional"
        assert [m.engine for m in prov1.meta] == ["mms_ctc", FALLBACK_ENGINE]
        assert "dp 失败" in prov1.meta[1].reason


def test_engine_load_failure_disables_all_windows(monkeypatch):
    import app.core.ctc_aligner as ca
    loads = {"n": 0}

    class Boom:
        def __init__(self):
            loads["n"] += 1
            raise RuntimeError("模型文件缺失")

    monkeypatch.setattr(ca, "CtcInferencer", Boom)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        # align_fn 走默认实现（会先 _ensure_inferencer）
        prov = SpanProvider(video=tmp / "v.mp4", tmp_base=tmp / "t",
                            extract_fn=lambda v, o: (o.write_bytes(b"x"), o)[1],
                            slice_fn=lambda w: tmp / "w.wav")
        w1 = WindowSegment(1, 0.0, 5.0, "第一段")
        w2 = WindowSegment(2, 5.0, 10.0, "第二段")
        with prov:
            _, s1 = prov(w1)
            _, s2 = prov(w2)
        assert loads["n"] == 1                                # 只尝试加载一次
        assert all(s.estimated for s in s1 + s2)              # 全部比例回退
        assert all(m.engine == FALLBACK_ENGINE for m in prov.meta)
        assert "engine_load_failed" in prov.meta[0].reason


def test_cancel_propagates_without_fallback():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cancel = threading.Event()
        cancel.set()

        def no_align(w, ch, c, p):
            raise AssertionError("取消后不应执行对齐")

        prov, win, _ = make_provider(tmp, no_align, cancel=cancel)
        with prov:
            with pytest.raises(OperationCancelled):
                prov(win)
        assert prov.meta == []                                 # 未回退、未记账


def test_progress_maps_window_fractions():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        seen = []
        prov = SpanProvider(video=tmp / "v.mp4", tmp_base=tmp / "t",
                             cancel=None, progress=seen.append,
                             align_fn=lambda w, ch, c, p: (p(0.5), fake_result(w.text))[1],
                             extract_fn=lambda v, o: (o.write_bytes(b"x"), o)[1],
                             slice_fn=lambda w: tmp / "w.wav")
        prov.set_total(2)
        with prov:
            prov(WindowSegment(1, 0.0, 5.0, "你好世界"))
            prov(WindowSegment(2, 5.0, 10.0, "你好世界"))
        # 每窗内部 0.5 → 全局 (i+0.5)/2
        assert seen == [0.25, 0.75]


# ---- run_embed 接线（stub 烧录/探针/SpanProvider，验证报告与回退路径） ----

class _StubProvider:
    """可编程 stub：windows 全对齐 / 指定窗口失败 / 构造即抛。"""
    mode = "all_ok"
    fail_indices: set = set()

    def __init__(self, video, tmp_base, cancel=None, progress=None, **kw):
        from app.core.script_normalizer import normalize
        from app.models.alignment import CharSpan
        self._normalize, self._CharSpan = normalize, CharSpan
        self.meta = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def set_total(self, n):
        pass

    def __call__(self, win):
        if win.index in self.fail_indices:
            from app.core.workflow.dub_alignment import FALLBACK_ENGINE
            from app.core.workflow.window_bridge import _window_spans
            self.meta.append(type("M", (), {"__dict__": {
                "index": win.index, "engine": FALLBACK_ENGINE,
                "reason": "stub 失败"}})())
            return _window_spans(win)
        norm = self._normalize(win.text)
        spans = []
        for i in range(len(norm.normalized)):
            o0, o1 = norm.orig_range_of(i, i + 1)
            spans.append(self._CharSpan(
                orig_start=o0, orig_end=o1, t0=win.t0 + i * 0.1,
                t1=win.t0 + (i + 1) * 0.1, method="mms_ctc", estimated=False))
        self.meta.append(type("M", (), {"__dict__": {
            "index": win.index, "engine": "mms_ctc", "reason": ""}})())
        return norm, spans


class _StubProbe:
    def __init__(self, duration):
        self.container_duration = duration
        self.width, self.height = 1920, 1080


def _embed_task(tmp_path):
    import json
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    (out / "demo_zh.mp4").write_bytes(b"fake")
    (out / "demo_zh.json").write_text(json.dumps([
        {"index": 1, "start": 0.0, "end": 3.0, "text": "a",
         "translation": "大家好缓存。", "tts_duration": 2.9},
        {"index": 2, "start": 3.2, "end": 5.8, "text": "b",
         "translation": "缓存提速。", "tts_duration": 2.5},
    ], ensure_ascii=False), encoding="utf-8")
    return task


def _patch_embed(monkeypatch, tmp_path):
    import app.core.workflow.dub_alignment as da
    import app.core.workflow.embed as emb
    monkeypatch.setattr(da, "SpanProvider", _StubProvider)
    monkeypatch.setattr(emb, "probe", lambda v: _StubProbe(6.0))
    monkeypatch.setattr(emb, "burn",
                        lambda v, s, o, st, crf=20, progress=None, cancel=None: o)
    monkeypatch.setattr(emb, "verify_output", lambda o, i: [])
    return emb


def test_run_embed_all_aligned_reports_mms_ctc(tmp_path, monkeypatch):
    emb = _patch_embed(monkeypatch, tmp_path)
    _StubProvider.mode = "all_ok"
    _StubProvider.fail_indices = set()
    result = emb.run_embed(_embed_task(tmp_path))
    import json
    rep = json.loads(result["report"].read_text(encoding="utf-8"))
    assert rep["timing_source"] == "mms_ctc"
    assert rep["alignment_windows"][0]["engine"] == "mms_ctc"
    assert not any(i["code"] == "ALIGN_WINDOW_FALLBACK" for i in rep["issues"])


def test_run_embed_partial_fallback_reports_mixed(tmp_path, monkeypatch):
    emb = _patch_embed(monkeypatch, tmp_path)
    _StubProvider.fail_indices = {2}
    result = emb.run_embed(_embed_task(tmp_path))
    import json
    rep = json.loads(result["report"].read_text(encoding="utf-8"))
    assert rep["timing_source"] == "mixed_mms_ctc_window_proportional"
    assert any(i["code"] == "ALIGN_WINDOW_FALLBACK" and "段 2" in i["message"]
               for i in rep["issues"])


def test_run_embed_provider_init_failure_full_fallback(tmp_path, monkeypatch):
    import app.core.workflow.dub_alignment as da
    emb = _patch_embed(monkeypatch, tmp_path)

    class BoomProvider(_StubProvider):
        def __init__(self, *a, **k):
            raise RuntimeError("音频提取失败")

    monkeypatch.setattr(da, "SpanProvider", BoomProvider)
    result = emb.run_embed(_embed_task(tmp_path))
    import json
    rep = json.loads(result["report"].read_text(encoding="utf-8"))
    assert rep["timing_source"] == "tts_window"
    assert any(i["code"] == "ALIGN_ENGINE_UNAVAILABLE" for i in rep["issues"])
