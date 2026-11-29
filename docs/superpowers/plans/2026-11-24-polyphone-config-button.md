# 多音字配置按钮实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 工作台右卡片"打开讲稿对齐"按钮改为"多音字配置（发音纠正）"，点击用 CotEditor（未装退系统默认）打开 v2 的 `video_translator/video_translator/config/default.yaml`，并移除讲稿对齐 GUI 入口。

**Architecture:** 单文件 UI 改动。复用 `WorkflowWindow._open_in_coteditor` 打开机制；新增静态方法 `_polyphone_yaml_path()` 负责路径解析（可 monkeypatch 以测缺文件分支）；`_open_align`/`btn_align`/`_align_win`/`alignCard` 全部移除，MainWindow 代码保留但不再被 GUI 引用。

**Tech Stack:** PySide6（offscreen 单测）、pytest、monkeypatch subprocess.Popen。

**Spec:** `docs/superpowers/specs/2026-11-24-polyphone-config-button-design.md`

## Global Constraints

- 测试遵循 `tests/unit/test_workflow_window.py` 既有模式：`pytest.importorskip("PySide6")`、`QT_QPA_PLATFORM=offscreen`、module 级 `qapp` fixture、autouse `no_modal`、`_FakeProc` 模拟 Popen 返回。
- 所有 pytest 命令在 `SmartSubtitleSync/` 下用 `.venv/bin/pytest` 执行。
- 注释默认不写；仅复制既有文案风格（按钮/标签文案含中文全角括号）。
- **提交注意**：`app/ui/workflow_window.py` 有 2 行在途未提交改动（54-63 行 progress 透传，依赖同样未提交的 v2_runner 改动）。本任务**不得**产生只含 workflow_window.py 部分改动的提交（那会把在途改动孤立提交成坏提交）。提交方式二选一：(a) 请用户先提交在途工作，再正常提交本任务；(b) 本任务改动并入用户下次提交（提交步骤改为"报告完成、不提交"）。默认 (b)，除非用户另有指示。

## Review Focus

1. default.yaml 不存在（仓库布局变动/分发缺文件）→ 点按钮应弹警告而非静默无动作 —— 测试：Task 1 Step 1 的 missing-file 用例（monkeypatch `_polyphone_yaml_path` 指向不存在文件，断言 warning 且无 Popen）。
2. 路径解析错层（`parents` 索引错、漏 `config/` 目录）→ 应精确落到 `video_translator/video_translator/config/default.yaml` 且文件真实存在 —— 测试：主打开用例从模块位置反推 expected，断言字符串相等 + `expected.exists()`。
3. 旧入口残留（`btn_align`/`_open_align`/`_align_win`/局部 `MainWindow` import）→ 应全部移除 —— 测试：`test_align_button_removed` 断言 `not hasattr`。
4. objectName 残留 `alignCard` 引发测试/样式漂移 → 同任务更新 `test_window_two_entry_cards` 断言为 `toolsCard`。
5. CotEditor 未装时静默失败 → 应回退系统默认应用并写日志 —— 已由既有 `test_subtitle_button_falls_back_when_coteditor_missing` 钉住共享实现 `_open_in_coteditor`，本任务复用同一方法，不新增重复测试。

---

### Task 1: 右卡片改版——多音字配置按钮替换讲稿对齐入口

**Files:**
- Modify: `SmartSubtitleSync/app/ui/workflow_window.py`（模块 docstring 第 3-6 行；卡片段 135-147；connect 158；`_open_align` 272-275）
- Modify: `SmartSubtitleSync/main.py:2`（docstring 去掉"讲稿对齐"入口表述）
- Test: `SmartSubtitleSync/tests/unit/test_workflow_window.py`

**Interfaces:**
- Consumes: `self._open_in_coteditor(path: Path)`（workflow_window.py:316，既有）；`self._open_path`、`QMessageBox.warning`。
- Produces:
  - `WorkflowWindow.btn_polyphone: QPushButton`，文案 `"多音字配置（发音纠正）"`，`setMinimumHeight(60)`
  - `WorkflowWindow._polyphone_yaml_path() -> Path`（staticmethod）：`Path(__file__).resolve().parents[2] / "video_translator/video_translator/config/default.yaml"`
  - `WorkflowWindow._open_polyphone()`：路径不存在 → `QMessageBox.warning(self, "配置文件不存在", ...)` 并 return；存在 → `self._open_in_coteditor(path)`
  - 卡片：`objectName="toolsCard"`，标签 `"<b>任务工具</b><br>汇总 · 视频字幕 · 多音字配置"`；按钮顺序 btn_polyphone → btn_summary → btn_subtitle
- Removes: `btn_align`、`_open_align`、`_align_win`、`from app.ui.main_window import MainWindow`、objectName `alignCard`

- [ ] **Step 1: 写失败测试（更新 2 个 + 新增 3 个用例）**

在 `tests/unit/test_workflow_window.py`：

(a) `test_window_two_entry_cards` 中 `"alignCard"` 改为 `"toolsCard"`，并加一行：

```python
    assert win.btn_polyphone.text() == "多音字配置（发音纠正）"
```

(b) 新增（放在 `_FakeProc` 定义之后，模式同 `test_subtitle_button_opens_with_coteditor`）：

```python
def test_polyphone_button_opens_default_yaml(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    import app.ui.workflow_window as ww
    expected = (Path(ww.__file__).resolve().parents[2]
                / "video_translator/video_translator/config/default.yaml")
    assert expected.exists()  # 仓库内真实文件
    win = make_window(tmp_path)
    opened = []
    monkeypatch.setattr(sp, "Popen",
                        lambda cmd, **kw: (opened.append(cmd), _FakeProc(0))[1])
    win._open_polyphone()
    assert len(opened) == 1
    assert opened[0][:3] == ["open", "-a", "CotEditor"]
    assert opened[0][-1] == str(expected)


def test_polyphone_button_missing_file_warns(qapp, tmp_path, monkeypatch):
    import subprocess as sp
    win = make_window(tmp_path)

    def no_spawn(cmd, **kw):
        raise AssertionError("文件不存在时不应调起打开命令")

    monkeypatch.setattr(sp, "Popen", no_spawn)
    monkeypatch.setattr(WorkflowWindow, "_polyphone_yaml_path",
                        staticmethod(lambda: tmp_path / "nope.yaml"))
    calls = []
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *a, **k: calls.append(a) or 0))
    win._open_polyphone()
    assert calls and "nope.yaml" in calls[0][2]  # 警告文案含实际缺失路径
```

(c) 新增（模式同 `test_editor_button_removed`）：

```python
def test_align_button_removed(qapp, tmp_path):
    # 讲稿对齐入口已按 2026-11-24 设计移除（MainWindow 代码保留）
    win = make_window(tmp_path)
    assert not hasattr(win, "btn_align")
    assert not hasattr(win, "_open_align")
    assert not hasattr(win, "_align_win")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `.venv/bin/pytest tests/unit/test_workflow_window.py -q`
Expected: FAIL（`AttributeError: btn_polyphone` / `_open_polyphone` / `_polyphone_yaml_path`；two_entry_cards 断言 `toolsCard` 失败）

- [ ] **Step 3: 实现（app/ui/workflow_window.py + main.py docstring）**

- 卡片段（135-147）：

```python
        # ---- 右卡片：任务工具 ----
        right = QFrame(objectName="toolsCard")
        right.setFrameShape(QFrame.StyledPanel)
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel("<b>任务工具</b><br>汇总 · 视频字幕 · 多音字配置"))
        self.btn_polyphone = QPushButton("多音字配置（发音纠正）")
        self.btn_polyphone.setMinimumHeight(60)
        rv.addWidget(self.btn_polyphone)
```

（`btn_summary`/`btn_subtitle`/`addStretch` 保持原顺序不动）

- 158 行 connect 改为 `self.btn_polyphone.clicked.connect(self._open_polyphone)`
- `_open_align`（272-275）整体替换为：

```python
    @staticmethod
    def _polyphone_yaml_path() -> Path:
        return (Path(__file__).resolve().parents[2]
                / "video_translator/video_translator/config/default.yaml")

    def _open_polyphone(self):
        path = self._polyphone_yaml_path()
        if not path.exists():
            QMessageBox.warning(
                self, "配置文件不存在",
                f"未找到 {path}\n请确认 video_translator 子树完整")
            return
        self._open_in_coteditor(path)
```

- 模块 docstring（第 3-6 行）改为描述右卡片"任务工具"（汇总/视频字幕/多音字配置）；`main.py:2` 改为 `"""SmartSubtitleSync 入口：视频工作台（翻译工作流 + 任务工具）。"""`

- [ ] **Step 4: 跑测试确认通过 + 快速回归**

Run: `.venv/bin/pytest tests/unit/test_workflow_window.py -q`
Expected: PASS（全部用例）
Run: `.venv/bin/pytest tests -m "not model" -q`
Expected: PASS（无回归）

- [ ] **Step 5: 提交（按 Global Constraints 的提交注意执行）**

默认方案 (b)：不单独提交，报告完成并提示用户该改动与在途 work 混在工作区，由用户下次提交一并处理。若用户选择 (a)：等用户提交在途工作后

```bash
git add SmartSubtitleSync/app/ui/workflow_window.py SmartSubtitleSync/main.py SmartSubtitleSync/tests/unit/test_workflow_window.py docs/superpowers/specs/2026-11-24-polyphone-config-button-design.md docs/superpowers/plans/2026-11-24-polyphone-config-button.md
git commit -m "feat: 工作台右卡片改为任务工具，多音字配置直达 v2 default.yaml"
```
