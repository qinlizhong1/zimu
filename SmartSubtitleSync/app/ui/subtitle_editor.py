"""字幕编辑器：EditorModel（纯逻辑）+ SubtitleEditorDialog（spec §12.2）。

编辑全部产生 EditRecord 并置 edited_by_user；original_text 永不改写。
重导出永远使用编辑器当前内存数据（write_srt），重烧录不触发对齐。
"""
from datetime import datetime
from pathlib import Path

from app.core.subtitle_writer import write_srt
from app.core.timeline_validator import validate
from app.models.subtitle import EditRecord, SubtitleCue


class EditorModel:
    def __init__(self, cues: list[SubtitleCue], media_duration: float,
                 video: Path | None = None, burn_style=None):
        self.cues = [c for c in cues]
        self.media_duration = media_duration
        self.video = video
        self.burn_style = burn_style
        self.history: list[EditRecord] = []

    # ---- 内部 ----
    def _now(self) -> str:
        return datetime.now().isoformat(timespec="seconds")

    def _get(self, cue_id: int) -> SubtitleCue:
        for c in self.cues:
            if c.index == cue_id:
                return c
        raise KeyError(f"cue {cue_id} 不存在")

    def _reindex(self):
        for i, c in enumerate(self.cues, start=1):
            c.index = i

    def validate_issues(self):
        rep = validate(self.cues, self.media_duration)
        return rep.errors + rep.warnings

    # ---- 编辑操作（均记录 EditRecord）----
    def edit_text(self, cue_id: int, new_text: str) -> EditRecord:
        c = self._get(cue_id)
        before = "\n".join(c.lines)
        rec = EditRecord(cue_id, "text", before, new_text, self._now())
        c.lines = new_text.split("\n")
        c.edited_by_user = True
        self.history.append(rec)
        return rec

    def edit_time(self, cue_id: int, start: float, end: float):
        c = self._get(cue_id)
        rec = EditRecord(cue_id, "time", f"{c.start:.3f},{c.end:.3f}",
                         f"{start:.3f},{end:.3f}", self._now())
        c.start, c.end = start, end
        c.edited_by_user = True
        self.history.append(rec)
        return rec, self.validate_issues()

    def delete(self, cue_id: int) -> EditRecord:
        c = self._get(cue_id)
        rec = EditRecord(cue_id, "delete", "\n".join(c.lines), "", self._now())
        self.cues.remove(c)
        self._reindex()
        self.history.append(rec)
        return rec

    def move_up(self, cue_id: int) -> EditRecord | None:
        i = next(j for j, c in enumerate(self.cues) if c.index == cue_id)
        if i == 0:
            return None
        self.cues[i - 1], self.cues[i] = self.cues[i], self.cues[i - 1]
        self._reindex()
        rec = EditRecord(cue_id, "reorder", str(i), str(i - 1), self._now())
        self.history.append(rec)
        return rec

    def move_down(self, cue_id: int) -> EditRecord | None:
        i = next(j for j, c in enumerate(self.cues) if c.index == cue_id)
        if i == len(self.cues) - 1:
            return None
        self.cues[i + 1], self.cues[i] = self.cues[i], self.cues[i + 1]
        self._reindex()
        rec = EditRecord(cue_id, "reorder", str(i), str(i + 1), self._now())
        self.history.append(rec)
        return rec

    # ---- 重导出 / 重烧录（不重跑对齐）----
    def export_srt(self, path: Path) -> list:
        """使用编辑器当前内存数据写出 SRT（禁止读磁盘旧文件）。"""
        return write_srt(self.cues, path, self.media_duration)

    def reburn(self, srt_path: Path, out_path: Path, progress=None,
               cancel=None) -> Path:
        from app.core.video_renderer import BurnStyle, burn
        style = self.burn_style or BurnStyle()
        return burn(self.video, srt_path, out_path, style,
                    progress=progress, cancel=cancel)


def _build_dialog():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout,
                                   QHeaderView, QMessageBox, QPlainTextEdit,
                                   QPushButton, QTableWidget,
                                   QTableWidgetItem, QVBoxLayout)

    class SubtitleEditorDialog(QDialog):
        """6 列表格编辑器：序号/开始/结束/文本/质量/复核。"""

        def __init__(self, model: EditorModel, parent=None):
            super().__init__(parent)
            self.model = model
            self.setWindowTitle("字幕编辑器")
            self.resize(860, 560)
            lay = QVBoxLayout(self)
            self.table = QTableWidget(0, 6)
            self.table.setHorizontalHeaderLabels(
                ["序号", "开始", "结束", "文本", "质量", "复核"])
            self.table.horizontalHeader().setSectionResizeMode(
                3, QHeaderView.Stretch)
            lay.addWidget(self.table)
            self.issue_view = QPlainTextEdit()
            self.issue_view.setReadOnly(True)
            self.issue_view.setMaximumHeight(120)
            lay.addWidget(self.issue_view)
            btns = QHBoxLayout()
            self.save_btn = QPushButton("保存并重生成 SRT")
            self.burn_btn = QPushButton("重新烧录")
            self.close_btn = QPushButton("关闭")
            for b in (self.save_btn, self.burn_btn, self.close_btn):
                btns.addWidget(b)
            lay.addLayout(btns)
            self.close_btn.clicked.connect(self.accept)
            self.save_btn.clicked.connect(self._save)
            self.table.itemChanged.connect(self._on_item_changed)
            self._reload()

        def _reload(self):
            self.table.blockSignals(True)
            self.table.setRowCount(len(self.model.cues))
            for r, c in enumerate(self.model.cues):
                vals = [str(c.index), f"{c.start:.3f}", f"{c.end:.3f}",
                        "\n".join(c.lines),
                        "-" if c.quality is None else f"{c.quality:.2f}",
                        "是" if c.needs_review else ""]
                for col, v in enumerate(vals):
                    it = QTableWidgetItem(v)
                    if col in (0, 4, 5):
                        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(r, col, it)
            self.table.blockSignals(False)
            self._refresh_issues()

        def _on_item_changed(self, item):
            cue_id = int(self.table.item(item.row(), 0).text())
            if item.column() in (1, 2):
                start = float(self.table.item(item.row(), 1).text())
                end = float(self.table.item(item.row(), 2).text())
                _, issues = self.model.edit_time(cue_id, start, end)
                self._refresh_issues(issues)
            elif item.column() == 3:
                self.model.edit_text(cue_id, item.text())

        def _refresh_issues(self, issues=None):
            if issues is None:
                issues = self.model.validate_issues()
            self.issue_view.setPlainText(
                "\n".join(f"[{i.severity}] {i.code}: {i.message}"
                          for i in issues) or "无问题")

        def _save(self):
            p, _ = QFileDialog.getSaveFileName(self, "重生成 SRT", "edited.srt",
                                               "SRT (*.srt)")
            if not p:
                return
            try:
                self.model.export_srt(Path(p))
                QMessageBox.information(
                    self, "已保存", f"SRT 已用编辑器当前数据写出:\n{p}")
            except Exception as ex:
                QMessageBox.critical(self, "导出失败", str(ex))

    return SubtitleEditorDialog


SubtitleEditorDialog = None  # Qt 可用时惰性构建（模型层测试不依赖 Qt）


def get_dialog_class():
    global SubtitleEditorDialog
    if SubtitleEditorDialog is None:
        SubtitleEditorDialog = _build_dialog()
    return SubtitleEditorDialog
