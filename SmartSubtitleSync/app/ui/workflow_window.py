"""工作台主窗（设计 §6.3）：第一屏两卡片并排。

左卡片「视频翻译工作流」：URL/本地视频 + 任务目录 + 三步按钮（各自手工
触发），进度/取消/日志/产物路径；右卡片「任务工具」：「多音字配置」用
CotEditor 打开 v2 default.yaml（tts.pronunciation_map，未装则退回默认
应用），「汇总.txt」打开任务产物 output/汇总.txt，「视频字幕」用
CotEditor 打开 output/input_zh.json。
步骤函数可注入（默认为 v2_runner/run_embed 真实实现），测试用 fake。
"""
import html
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton,
                               QVBoxLayout, QWidget)

from app.core.errors import OperationCancelled
from app.core.workflow.v2_runner import (WorkflowCancelled, run_step1,
                                         run_step2)


def _coteditor_installed() -> bool:
    return any(Path(p).exists() for p in (
        "/Applications/CotEditor.app",
        str(Path.home() / "Applications" / "CotEditor.app")))


class WorkflowWorker(QThread):
    progress = Signal(float)
    log = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        try:
            result = self._fn(self._emit_progress, self.cancel_event,
                              self._emit_log)
        except (WorkflowCancelled, OperationCancelled):
            # 烧录/对齐内核抛的取消也归中性，不走失败红字
            self.cancelled.emit()
            return
        except Exception as ex:
            self.failed.emit(str(ex))
            return
        self.finished_ok.emit(result)

    def _emit_progress(self, frac):
        self.progress.emit(frac)

    def _emit_log(self, line):
        self.log.emit(str(line))


def _default_step_fns():
    def step1(url: str, task_dir: Path):
        return lambda p, c, log=None: {"video": run_step1(
            url, Path(task_dir), cancel=c, on_line=log, progress=p)}

    def step2(task_dir: Path):
        return lambda p, c, log=None: {"video": run_step2(
            Path(task_dir), cancel=c, on_line=log, progress=p)}

    def step3(task_dir: Path):
        from app.core.workflow.embed import run_embed
        return lambda p, c, log=None: run_embed(
            Path(task_dir), progress=p, cancel=c)

    return step1, step2, step3


class WorkflowWindow(QMainWindow):
    def __init__(self, step1_fn=None, step2_fn=None, step3_fn=None):
        super().__init__()
        self.setWindowTitle("视频工作台")
        self.resize(860, 560)
        d1, d2, d3 = _default_step_fns()
        # 注入契约：step fn = (progress, cancel) -> dict；None 时点击时用默认工厂
        self._step1_fn = step1_fn
        self._step2_fn = step2_fn
        self._step3_fn = step3_fn
        self._default1, self._default2, self._default3 = d1, d2, d3
        self.worker: WorkflowWorker | None = None

        central = QWidget()
        root = QHBoxLayout(central)

        # ---- 左卡片：视频翻译工作流 ----
        left = QFrame(objectName="translateCard")
        left.setFrameShape(QFrame.StyledPanel)
        lv = QVBoxLayout(left)
        lv.addWidget(QLabel("<b>视频翻译工作流</b><br>英文视频 → 中文配音 → 中文字幕"))

        row1 = QHBoxLayout()
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("视频 URL（YouTube/B站/X/TikTok）或本地文件路径")
        b_url = QPushButton("浏览…")
        row1.addWidget(self.url_edit, stretch=1)
        row1.addWidget(b_url)
        lv.addLayout(row1)

        row2 = QHBoxLayout()
        self.taskdir_edit = QLineEdit()
        self.taskdir_edit.setPlaceholderText("任务目录（三步产物都放这里）")
        b_dir = QPushButton("浏览…")
        row2.addWidget(self.taskdir_edit, stretch=1)
        row2.addWidget(b_dir)
        lv.addLayout(row2)

        self.btn_step1 = QPushButton("① 下载翻译配音（无字幕）")
        self.btn_step2 = QPushButton("② 按当前译文重配音")
        self.btn_step3 = QPushButton("③ 嵌入中文字幕")
        for b in (self.btn_step1, self.btn_step2, self.btn_step3):
            lv.addWidget(b)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        lv.addWidget(self.progress)
        self.result_label = QLabel("")
        self.result_label.setWordWrap(True)
        lv.addWidget(self.result_label)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        lv.addWidget(self.log_view, stretch=1)
        row_btn = QHBoxLayout()
        self.cancel_btn = QPushButton("取消")
        self.open_btn = QPushButton("打开任务目录")
        self.btn_clear = QPushButton("清屏并刷新状态")
        self.btn_settings = QPushButton("设置…")
        row_btn.addWidget(self.cancel_btn)
        row_btn.addWidget(self.open_btn)
        row_btn.addWidget(self.btn_clear)
        row_btn.addWidget(self.btn_settings)
        lv.addLayout(row_btn)

        # ---- 右卡片：任务工具 ----
        right = QFrame(objectName="toolsCard")
        right.setFrameShape(QFrame.StyledPanel)
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel("<b>任务工具</b><br>汇总 · 字幕 · 术语表 · 多音字"))
        self.btn_polyphone = QPushButton("多音字配置（发音纠正）")
        self.btn_polyphone.setMinimumHeight(60)
        rv.addWidget(self.btn_polyphone)
        self.btn_glossary = QPushButton("术语表（翻译一致）")
        rv.addWidget(self.btn_glossary)
        self.btn_summary = QPushButton("汇总.txt")
        rv.addWidget(self.btn_summary)
        self.btn_subtitle = QPushButton("视频字幕")
        rv.addWidget(self.btn_subtitle)
        rv.addStretch(1)

        root.addWidget(left, stretch=3)
        root.addWidget(right, stretch=2)
        self.setCentralWidget(central)

        b_url.clicked.connect(self._pick_file)
        b_dir.clicked.connect(self._pick_dir)
        self.btn_step1.clicked.connect(lambda: self._launch_step(1))
        self.btn_step2.clicked.connect(lambda: self._launch_step(2))
        self.btn_step3.clicked.connect(lambda: self._launch_step(3))
        self.btn_polyphone.clicked.connect(self._open_polyphone)
        self.btn_glossary.clicked.connect(self._open_glossary)
        self.btn_summary.clicked.connect(self._open_summary)
        self.btn_subtitle.clicked.connect(self._open_subtitles)
        self.cancel_btn.clicked.connect(self.cancel)
        self.open_btn.clicked.connect(self._open_task_dir)
        self.btn_clear.clicked.connect(self._clear_and_refresh)
        self.btn_settings.clicked.connect(self._open_settings)

    # ---- 输入 ----
    def _pick_file(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择视频", "",
                                           "视频 (*.mp4 *.mov *.mkv *.avi *.flv);;所有文件 (*)")
        if p:
            self.url_edit.setText(p)

    def _pick_dir(self):
        p = QFileDialog.getExistingDirectory(self, "选择任务目录")
        if p:
            self.taskdir_edit.setText(p)

    # ---- 执行 ----
    def _log(self, msg, color: str | None = None):
        """追加一行日志；收尾行带色（完成绿/失败红，HTML 转义保内容安全）。"""
        if color:
            self.log_view.appendHtml(
                f'<span style="color:{color}">{html.escape(str(msg))}</span>')
        else:
            self.log_view.appendPlainText(str(msg))

    def _launch_step(self, which: int):
        if self.worker is not None and self.worker.isRunning():
            return
        task_dir = self.taskdir_edit.text().strip()
        if which in (2, 3) and not task_dir:
            QMessageBox.warning(self, "缺少任务目录", "步骤②③需要任务目录")
            return
        if which == 1:
            url = self.url_edit.text().strip()
            if not url:
                QMessageBox.warning(self, "缺少输入", "请填写视频 URL 或本地文件路径")
                return
            if not task_dir:
                QMessageBox.warning(self, "缺少任务目录", "请选择任务目录")
                return
            fn = self._step1_fn or self._default1(url, Path(task_dir))
        elif which == 2:
            fn = self._step2_fn or self._default2(Path(task_dir))
        else:
            fn = self._step3_fn or self._default3(Path(task_dir))

        self.progress.setValue(0)
        self.result_label.setText("")
        for b in (self.btn_step1, self.btn_step2, self.btn_step3):
            b.setEnabled(False)
        self.worker = WorkflowWorker(fn)
        self.worker.progress.connect(
            lambda f: self.progress.setValue(int(f * 100)))
        self.worker.log.connect(self._log)
        self.worker.finished_ok.connect(self._on_done)
        self.worker.failed.connect(self._on_fail)
        self.worker.cancelled.connect(self._on_cancel)
        self._log(f"步骤{'①②③'[which - 1]} 开始…")
        self.worker.start()

    def cancel(self):
        if self.worker is not None:
            self._log("请求取消…")
            self.worker.cancel()

    def _restore_buttons(self):
        for b in (self.btn_step1, self.btn_step2, self.btn_step3):
            b.setEnabled(True)

    def _refresh_status(self):
        """只读扫描任务目录，更新状态区（不动日志/进度）。"""
        from app.core.workflow.task_status import format_status, scan_task_status
        task_dir = self.taskdir_edit.text().strip()
        if not task_dir:
            return
        try:
            self.result_label.setText(
                format_status(scan_task_status(Path(task_dir))))
        except Exception as ex:
            self.result_label.setText(f"状态扫描失败: {ex}")

    def _clear_and_refresh(self):
        """清屏 + 刷新三步真实状态（随时可点，不影响运行中的任务）。"""
        self.log_view.clear()
        self.progress.setValue(0)
        if not self.taskdir_edit.text().strip():
            self.result_label.setText("请先填写任务目录")
            return
        self._refresh_status()

    def _on_done(self, result: dict):
        self._restore_buttons()
        self.progress.setValue(100)
        video = result.get("video") or (result.get("srt") if isinstance(result, dict) else None)
        self._log(f"完成: {video or result}", color="#2e7d32")
        self._refresh_status()  # 完成后刷新状态区（产物路径保留在日志）

    def _on_fail(self, msg: str):
        self._restore_buttons()
        self._log(f"失败: {msg}", color="#c62828")
        QMessageBox.warning(self, "步骤失败", msg)

    def _on_cancel(self):
        """用户取消：恢复按钮 + 中性提示，不走失败红字/弹窗。"""
        self._restore_buttons()
        self._log("已取消", color="#8d6e63")

    # ---- 其他入口 ----
    def _open_settings(self):
        """设置对话框：保存到用户级配置（~/.SmartSubtitleSync/config.json），
        load_config 默认合并；下一次点击步骤按钮即用新参数。"""
        from app.ui.settings_dialog import get_settings_dialog_class
        from app.utils.config import USER_CONFIG_PATH, load_config
        dlg = get_settings_dialog_class()(load_config(), USER_CONFIG_PATH, self)
        dlg.exec()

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

    @staticmethod
    def _glossary_path() -> Path:
        return Path("~/.video_translator/glossary.yaml").expanduser()

    def _open_glossary(self):
        """术语表编辑入口：缺文件时先落一份注释模板再打开。"""
        path = self._glossary_path()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "# 视频翻译术语表（term → 统一译法）。\n"
                "# 值 = 英文原样表示保留英文不翻译（讲师口播即说英文）。\n"
                "# 遇到前后不一致的译法就加一行，下一次步骤①生效。\n"
                "# 示例：\n"
                '# "page table": "页表"\n'
                '# "inode": "inode"\n',
                encoding="utf-8")
        self._open_in_coteditor(path)

    def _open_summary(self):
        task_dir = self.taskdir_edit.text().strip()
        if not task_dir:
            QMessageBox.warning(self, "缺少任务目录", "请先填写任务目录")
            return
        path = Path(task_dir) / "output" / "汇总.txt"
        if not path.exists():
            QMessageBox.warning(
                self, "汇总.txt 不存在",
                f"未找到 {path}\n请先完成步骤①/②（汇总由翻译配音管线生成）")
            return
        self._open_path(path)

    def _open_subtitles(self):
        task_dir = self.taskdir_edit.text().strip()
        if not task_dir:
            QMessageBox.warning(self, "缺少任务目录", "请先填写任务目录")
            return
        out = Path(task_dir) / "output"
        # 本地视频任务 stem 不一定是 input：取最新 *_zh.json（与步骤③语义一致）
        cands = [p for p in out.glob("*_zh.json")
                 if "_original" not in p.name] if out.exists() else []
        if not cands:
            QMessageBox.warning(
                self, "字幕 JSON 不存在",
                f"未找到 {out}/*_zh.json\n请先完成步骤①（分段译文由翻译配音管线生成）")
            return
        self._open_in_coteditor(max(cands, key=lambda p: p.stat().st_mtime))

    def _open_task_dir(self):
        d = self.taskdir_edit.text().strip()
        if not d:
            return
        self._open_path(Path(d))

    @staticmethod
    def _open_path(path: Path):
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def _open_in_coteditor(self, path: Path):
        """有 CotEditor 直接打开（fire-and-forget）；否则退回系统默认应用。

        探测用 App 目录存在性判断——不在 GUI 线程 wait 子进程。
        """
        if sys.platform != "darwin":
            self._open_path(path)
            return
        if not _coteditor_installed():
            self._log("未找到 CotEditor，已用系统默认应用打开", color="#9a6700")
            self._open_path(path)
            return
        subprocess.Popen(["open", "-a", "CotEditor", str(path)])
