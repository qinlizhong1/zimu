"""主窗口：三视图之一（spec §12.1）。开始前环境自检+媒体预检；
运行中禁用开始；关闭运行中任务需确认；Worker 信号驱动进度与日志。"""
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton,
                               QVBoxLayout, QWidget)

from app.core.script_normalizer import ScriptDecodeError, load_script
from app.core.video_renderer import check_env
from app.ui.worker import PipelineWorker
from app.utils.config import load_config


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SmartSubtitleSync 智能字幕同步")
        self.worker: PipelineWorker | None = None
        self.last_output_dir: Path | None = None

        central = QWidget()
        layout = QVBoxLayout(central)

        def file_row(caption, button_text):
            row = QHBoxLayout()
            row.addWidget(QLabel(caption))
            edit = QLineEdit()
            edit.setReadOnly(False)
            btn = QPushButton(button_text)
            row.addWidget(edit, stretch=1)
            row.addWidget(btn)
            layout.addLayout(row)
            return edit, btn

        self.video_edit, b1 = file_row("视频文件:", "选择…")
        self.script_edit, b2 = file_row("讲稿文件:", "选择…")
        self.outdir_edit, b3 = file_row("输出目录:", "选择…")
        b1.clicked.connect(lambda: self._pick_file(self.video_edit, "视频 (*.mp4 *.mov *.mkv *.avi);;所有文件 (*)"))
        b2.clicked.connect(lambda: self._pick_file(self.script_edit, "文本 (*.txt);;所有文件 (*)"))
        b3.clicked.connect(lambda: self._pick_dir(self.outdir_edit))

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.stage_label = QLabel("就绪")
        layout.addWidget(self.progress)
        layout.addWidget(self.stage_label)

        btns = QHBoxLayout()
        self.start_btn = QPushButton("开始")
        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setEnabled(False)
        self.open_btn = QPushButton("打开输出目录")
        self.open_btn.setEnabled(False)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.open_btn)
        layout.addLayout(btns)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        layout.addWidget(self.log_view, stretch=1)

        self.setCentralWidget(central)
        self.start_btn.clicked.connect(self._start)
        self.cancel_btn.clicked.connect(self._cancel)
        self.open_btn.clicked.connect(self._open_output)

    # ---- 选择器 ----
    def _pick_file(self, edit: QLineEdit, flt: str):
        p, _ = QFileDialog.getOpenFileName(self, "选择文件", "", flt)
        if p:
            edit.setText(p)

    def _pick_dir(self, edit: QLineEdit):
        p = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if p:
            edit.setText(p)

    # ---- 运行 ----
    def _log(self, msg: str):
        self.log_view.appendPlainText(msg)

    def _start(self):
        video = Path(self.video_edit.text().strip())
        script = Path(self.script_edit.text().strip())
        outdir = Path(self.outdir_edit.text().strip())
        for p, name in ((video, "视频"), (script, "讲稿"), (outdir, "输出目录")):
            if not p:
                QMessageBox.warning(self, "缺少输入", f"请选择{name}")
                return

        report = check_env()
        if not report.ok:
            lines = "\n".join(f"· {i.name}: {i.detail}\n  指引: {i.guidance}"
                              for i in report.failures)
            QMessageBox.warning(self, "环境自检未通过", lines)
            return

        try:
            from app.core.media_probe import probe
            info = probe(video)
            self._log(f"媒体: {info.width}x{info.height} @ {info.fps:.1f}fps, "
                      f"{info.container_duration:.1f}s")
            load_script(script)
        except Exception as ex:
            QMessageBox.critical(self, "预检失败", str(ex))
            return

        from app.core.task_manager import TaskInputs
        inputs = TaskInputs(video=video, script=script, output_dir=outdir,
                            cfg=load_config())
        self.worker = PipelineWorker(inputs)
        self.worker.stage_changed.connect(self.stage_label.setText)
        self.worker.progress.connect(
            lambda f: self.progress.setValue(int(f * 100)))
        self.worker.log.connect(self._log)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.progress.setValue(0)
        self.worker.start()

    def _cancel(self):
        if self.worker is not None:
            self._log("请求取消…")
            self.worker.cancel()

    def _on_finished(self, result):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.open_btn.setEnabled(True)
        self.stage_label.setText("完成")
        self.progress.setValue(100)
        self.last_output_dir = result.outputs.get("task_dir")
        out = result.outputs.get("video") or result.outputs.get("srt")
        if out is not None:
            self.last_output_dir = out.parent
        self._log(f"任务完成: {result.message}")
        QMessageBox.information(self, "完成", f"任务完成\n输出: {out or ''}")

    def _on_failed(self, msg: str):
        self.start_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.stage_label.setText("失败/取消")
        self._log(f"任务结束: {msg}")

    def _open_output(self):
        d = str(self.last_output_dir) if self.last_output_dir else \
            self.outdir_edit.text().strip()
        if not d:
            return
        if sys.platform == "darwin":
            subprocess.Popen(["open", d])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", d])
        else:
            subprocess.Popen(["xdg-open", d])

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            ret = QMessageBox.question(
                self, "任务运行中", "任务仍在运行，取消并退出？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ret != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.cancel()
            self.worker.wait(10000)
        event.accept()
