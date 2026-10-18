# -*- coding: utf-8 -*-
"""Task 20 故障注入：恢复路径专项（state 损坏 / 产物丢失）。"""
import json
import shutil

import pytest

from app.core.task_manager import TaskInputs, TaskManager
from app.utils.config import AppConfig

from tests.unit.test_task_manager import make_fakes, make_inputs


def test_corrupted_state_json_full_rerun(tmp_path):
    inputs = make_inputs(tmp_path)
    impls1, _ = make_fakes(cancel_after="srt")
    import threading
    res1 = TaskManager(inputs, stage_impls=impls1).run(
        cancel=threading.Event())
    assert res1.stage.value == "cancelled"

    # 损坏 state.json → 该任务目录不可恢复 → 全量重跑
    for state in res1.outputs["task_dir"].glob("state.json"):
        state.write_text("{corrupted", encoding="utf-8")
    impls2, calls2 = make_fakes()
    res2 = TaskManager(inputs, stage_impls=impls2).run()
    assert res2.ok
    assert calls2 == ["probe", "extract", "align", "segment", "srt", "burn",
                      "verify"]


def test_missing_final_artifact_reruns_from_burn(tmp_path):
    inputs = make_inputs(tmp_path)
    impls1, _ = make_fakes()
    res1 = TaskManager(inputs, stage_impls=impls1).run()
    assert res1.ok and res1.outputs["srt"].exists()

    # 烧录产物丢失 → 恢复从 burn 重跑（srt 仍复用）
    res1.outputs["video"].unlink()
    impls2, calls2 = make_fakes()
    res2 = TaskManager(inputs, stage_impls=impls2).run()
    assert res2.ok
    assert calls2 == ["burn", "verify"]
