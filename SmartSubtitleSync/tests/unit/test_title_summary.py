# -*- coding: utf-8 -*-
"""发布物料（60 标题 + 5 版总结）：假 LLM 客户端，无网络。"""
import json
from pathlib import Path

import pytest

from app.core.workflow import title_summary as ts


class FakeClient:
    """按调用次序弹出预设响应；responses 为 (content) 列表。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

        class _Completions:
            @staticmethod
            def create(**kw):
                return FakeClient._Msg(self.responses.pop(0) if self.responses else "[]")

        class _Chat:
            completions = _Completions()
        self.chat = _Chat()

    class _Msg:
        def __init__(self, content):
            self.choices = [type("C", (), {"message": type("M", (), {"content": content})()})()]


def _titles_txt(n=60):
    return json.dumps([f"爆款标题第{i}号，讲透底层原理" for i in range(1, n + 1)],
                      ensure_ascii=False)


def _summary(txt="字"):
    return txt * 180  # 180 字（不含空白）


ZH_JSON_ROWS = [{"index": 1, "translation": "这是中文译文第一段。"},
                {"index": 2, "translation": "这是第二段。"}]


def _task(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    zh = task / "input_zh.json"
    zh.write_text(json.dumps(ZH_JSON_ROWS, ensure_ascii=False), encoding="utf-8")
    return task, zh


def test_happy_path_file_format(tmp_path):
    task, zh = _task(tmp_path)
    client = FakeClient([
        f"```json\n{_titles_txt()}\n```",                # 标题（带围栏）
        json.dumps([_summary(str(i)) for i in range(5)], ensure_ascii=False),
    ])
    path, notes = ts.generate_publish_materials(task, zh, client=client)
    assert path == task / "标题与总结.txt" and notes == []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    seps = [i for i, ln in enumerate(lines) if ln == ts.SEPARATOR]
    assert len(seps) == 5                                   # 标题|总1|总2|总3|总4|总5
    assert lines[0] == "1. 爆款标题第1号，讲透底层原理"
    assert lines[seps[0] - 1].startswith("60. ")
    assert lines[seps[0] + 1] == _summary("0")
    assert text.endswith("\n")


def test_titles_short_retry_then_accept(tmp_path):
    task, zh = _task(tmp_path)
    client = FakeClient([
        _titles_txt(45),            # 第一次不足（且重试取更优）
        _titles_txt(58),            # 重试仍不足 → 接受 58 + note
        json.dumps([_summary() for _ in range(5)], ensure_ascii=False),
    ])
    path, notes = ts.generate_publish_materials(task, zh, client=client)
    assert path is not None
    assert any("58/60" in n for n in notes)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[57].startswith("58. ")
    assert not any(ln.startswith("59.") for ln in lines)


def test_titles_truncated_to_60(tmp_path):
    task, zh = _task(tmp_path)
    client = FakeClient([
        _titles_txt(65),
        json.dumps([_summary(str(i)) for i in range(5)], ensure_ascii=False),
    ])
    path, notes = ts.generate_publish_materials(task, zh, client=client)
    assert notes == []
    lines = path.read_text(encoding="utf-8").splitlines()
    assert not any(ln.startswith("61.") for ln in lines)


def test_summary_char_count_validation_and_merge(tmp_path):
    """149/251 字的版本被拒；跨重试合并有效版本，重复不收。"""
    task, zh = _task(tmp_path)
    short = "短" * 149
    long_ = "长" * 251
    client = FakeClient([
        _titles_txt(),
        json.dumps([short, long_, _summary("A"), _summary("B")], ensure_ascii=False),
        json.dumps([_summary("A"), _summary("C"), _summary("D"), _summary("E")],
                   ensure_ascii=False),
    ])
    path, notes = ts.generate_publish_materials(task, zh, client=client)
    assert path is not None and notes == []
    text = path.read_text(encoding="utf-8")
    assert _summary("A") in text and _summary("E") in text
    assert short not in text and long_ not in text
    assert text.count(ts.SEPARATOR) == 5


def test_llm_total_failure_no_file_with_notes(tmp_path):
    class BoomClient(FakeClient):
        def __init__(self):
            super().__init__([])
            self.chat = type("B", (), {"completions": type(
                "C", (), {"create": staticmethod(lambda **k: (_ for _ in ()).throw(RuntimeError("网络断了")))})})()

    task, zh = _task(tmp_path)
    path, notes = ts.generate_publish_materials(task, zh, client=BoomClient())
    assert path is None
    assert any("0/60" in n for n in notes)


def test_no_api_key_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "load_deepseek_config",
                        lambda override=None: {"api_key": "", "base_url": "", "model": ""})
    task, zh = _task(tmp_path)
    path, notes = ts.generate_publish_materials(task, zh, cfg_override={})
    assert path is None and any("API key" in n for n in notes)


def test_empty_translation_skips(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    zh = task / "input_zh.json"
    zh.write_text(json.dumps([{"index": 1, "translation": ""}]), encoding="utf-8")
    client = FakeClient([])
    path, notes = ts.generate_publish_materials(task, zh, client=client)
    assert path is None and any("无中文译文" in n for n in notes)


# ---- run_embed 接线：发布物料随步骤③生成，失败不影响成片 ----

def _patch_embed(monkeypatch, tmp_path, publish=True):
    import app.core.workflow.embed as emb
    real_load = emb.load_config

    def patched(path=None):
        cfg = real_load(path)
        cfg.workflow["embed_forced_alignment"] = False
        cfg.workflow["publish_materials"] = publish
        return cfg

    monkeypatch.setattr(emb, "load_config", patched)
    monkeypatch.setattr(emb, "probe", lambda v: type(
        "I", (), {"container_duration": 6.0, "width": 1920, "height": 1080})())
    monkeypatch.setattr(emb, "burn",
                        lambda v, s, o, st, crf=20, progress=None, cancel=None:
                        (o.write_bytes(b"v"), o)[1])
    monkeypatch.setattr(emb, "verify_output", lambda o, i: [])
    return emb


def _task_with_zh(tmp_path):
    import json as _json
    task = tmp_path / "task"
    out = task / "output"
    out.mkdir(parents=True)
    (out / "demo_zh.mp4").write_bytes(b"v")
    (out / "demo_zh.json").write_text(_json.dumps([
        {"index": 1, "start": 0.0, "end": 3.0, "text": "a",
         "translation": "大家好缓存。", "tts_duration": 2.9}],
        ensure_ascii=False), encoding="utf-8")
    return task


def test_run_embed_publish_success(tmp_path, monkeypatch):
    import app.core.workflow.title_summary as tsm
    emb = _patch_embed(monkeypatch, tmp_path)

    def fake_gen(task_dir, zh_json, cancel=None, **kw):
        p = task_dir / "标题与总结.txt"
        p.write_text("1. 标题甲\n2. 标题乙\n" + ts.SEPARATOR + "\n总结一\n"
                     + ts.SEPARATOR + "\n总结二\n", encoding="utf-8")
        return p, []

    monkeypatch.setattr(tsm, "generate_publish_materials", fake_gen)
    result = emb.run_embed(_task_with_zh(tmp_path))
    import json
    rep = json.loads(result["report"].read_text(encoding="utf-8"))
    assert rep["publish"]["file"] == "标题与总结.txt"
    assert rep["publish"]["titles"] == 2 and rep["publish"]["summaries"] == 2
    assert not any(i["code"].startswith("PUBLISH") for i in rep["issues"])
    assert (tmp_path / "task" / "标题与总结.txt").exists()


def test_run_embed_publish_skip_does_not_fail(tmp_path, monkeypatch):
    import app.core.workflow.title_summary as tsm
    emb = _patch_embed(monkeypatch, tmp_path)

    monkeypatch.setattr(tsm, "generate_publish_materials",
                        lambda *a, **k: (None, ["未配置 DeepSeek API key"]))
    result = emb.run_embed(_task_with_zh(tmp_path))
    import json
    rep = json.loads(result["report"].read_text(encoding="utf-8"))
    assert rep["status"] == "done"                       # 成片不受影响
    assert rep["publish"]["file"] is None
    assert any(i["code"] == "PUBLISH_MATERIALS_SKIPPED" for i in rep["issues"])
    assert result["video"].exists()


def test_summary_version_prefix_cleaned(tmp_path):
    task, zh = _task(tmp_path)
    client = FakeClient([
        _titles_txt(),
        json.dumps(["版本一：" + _summary(chr(0x41 + i)) for i in range(5)],
                   ensure_ascii=False),
    ])
    path, notes = ts.generate_publish_materials(task, zh, client=client)
    assert path is not None and notes == []
    text = path.read_text(encoding="utf-8")
    assert "版本一：" not in text
    assert _summary("A") in text


def test_load_deepseek_config_expands_env(tmp_path, monkeypatch):
    """v2 同语义：${VAR} 展开为环境变量（config.yaml 常见写法）。"""
    p = tmp_path / "config.yaml"
    p.write_text("engines:\n  deepseek:\n"
                 "    api_key: ${DEEPSEEK_API_KEY}\n"
                 "    base_url: https://x.example/v1\n", encoding="utf-8")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-real")
    cfg = ts.load_deepseek_config(path=p)
    assert cfg["api_key"] == "sk-real"
    assert cfg["base_url"] == "https://x.example/v1"


def test_load_deepseek_config_env_missing_to_empty(tmp_path, monkeypatch):
    p = tmp_path / "config.yaml"
    p.write_text("engines:\n  deepseek:\n"
                 "    api_key: ${DEEPSEEK_API_KEY}\n", encoding="utf-8")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    cfg = ts.load_deepseek_config(path=p)
    assert cfg["api_key"] == ""


def test_valid_titles_keeps_digit_leading_content():
    """“3.5 毫米工艺”是内容不是编号：不得被当序号剥掉。"""
    got = ts._valid_titles(["3.5 毫米工艺制程详解", "12. 真正的编号标题",
                            "256 个槽位怎么用"])
    assert got[0] == "3.5 毫米工艺制程详解"
    assert got[1] == "真正的编号标题"
    assert got[2] == "256 个槽位怎么用"
