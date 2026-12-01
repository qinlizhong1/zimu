# -*- coding: utf-8 -*-
"""设置对话框：分段/变速参数编辑、min<max 校验、用户级配置默认合并。"""
import json
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from app.ui.settings_dialog import get_settings_dialog_class  # noqa: E402
from app.utils.config import USER_CONFIG_PATH, load_config  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_modal(monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: 0))


def _dialog(qapp, tmp_path, workflow=None):
    cfg = load_config()
    if workflow:
        cfg.workflow.update(workflow)
    dlg = get_settings_dialog_class()(cfg, tmp_path / "user.json")
    return dlg


def test_segment_fields_roundtrip(qapp, tmp_path):
    dlg = _dialog(qapp, tmp_path, workflow={"segment_min": 20, "segment_max": 50,
                                            "tts_speed_up_limit": 1.8})
    assert dlg.wf_seg_min.value() == 20
    assert dlg.wf_seg_max.value() == 50
    assert dlg.wf_speed.value() == 1.8
    dlg.wf_seg_min.setValue(25)
    dlg.wf_seg_max.setValue(60)
    dlg.wf_speed.setValue(2.0)
    dlg._save()
    saved = json.loads((tmp_path / "user.json").read_text(encoding="utf-8"))
    assert saved["workflow"]["segment_min"] == 25
    assert saved["workflow"]["segment_max"] == 60
    assert saved["workflow"]["tts_speed_up_limit"] == 2.0


def test_segment_min_must_be_less_than_max(qapp, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    dlg = _dialog(qapp, tmp_path)
    dlg.wf_seg_min.setValue(40)
    dlg.wf_seg_max.setValue(35)
    dlg._save()
    assert calls                                   # 弹了校验提示
    assert not (tmp_path / "user.json").exists()   # 未保存
    assert not dlg.result()                        # 对话框未关闭


def test_user_config_merged_by_default(qapp, tmp_path, monkeypatch):
    """load_config() 默认自动合并 ~/.SmartSubtitleSync/config.json。"""
    monkeypatch.setattr("app.utils.config.USER_CONFIG_PATH",
                        tmp_path / "user.json")
    (tmp_path / "user.json").write_text(json.dumps(
        {"workflow": {"segment_max": 45}}), encoding="utf-8")
    cfg = load_config()
    assert cfg.workflow["segment_max"] == 45        # 用户覆盖
    assert cfg.workflow["segment_min"] == 15        # 默认仍在
    assert cfg.workflow["embed_forced_alignment"] is True  # 其它默认不受影响


def test_user_config_absent_falls_back(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr("app.utils.config.USER_CONFIG_PATH",
                        tmp_path / "not_exist.json")
    cfg = load_config()
    assert cfg.workflow["segment_min"] == 15
    assert cfg.workflow["segment_max"] == 35


def test_workflow_window_settings_button(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QPushButton
    from app.ui import workflow_window as ww

    opened = []

    class StubDlg:
        def __init__(self, cfg, path, parent=None):
            opened.append((cfg.workflow.get("segment_max"), path))

        def exec(self):
            return 0

    import app.ui.settings_dialog as sd
    monkeypatch.setattr(sd, "get_settings_dialog_class", lambda: StubDlg)
    win = ww.WorkflowWindow()
    btns = [b.text() for b in win.findChildren(QPushButton)]
    assert "设置…" in btns
    win.btn_settings.click()
    assert opened and opened[0][0] == 35            # 以当前配置打开
    assert str(opened[0][1]).endswith("config.json")


def test_save_creates_missing_parent_dirs(qapp, tmp_path):
    """真实缺陷回归：~/.SmartSubtitleSync 首存时父目录不存在 → 必须自动创建。"""
    nested = tmp_path / "SmartSubtitleSync-like" / "config.json"
    dlg = _dialog(qapp, tmp_path, workflow={"segment_min": 20, "segment_max": 40})
    dlg.config_path = nested
    dlg._save()
    assert nested.exists()
    from app.utils.config import load_config
    back = load_config(nested)
    assert back.workflow["segment_min"] == 20
    assert back.workflow["segment_max"] == 40


def test_review_checkbox_roundtrip(qapp, tmp_path):
    dlg = _dialog(qapp, tmp_path, workflow={"deepseek_review": False})
    assert dlg.wf_review.isChecked() is False
    dlg.wf_review.setChecked(True)
    dlg._save()
    saved = json.loads((tmp_path / "user.json").read_text(encoding="utf-8"))
    assert saved["workflow"]["deepseek_review"] is True


def test_review_checkbox_default_on(qapp, tmp_path):
    dlg = _dialog(qapp, tmp_path)
    assert dlg.wf_review.isChecked() is True
