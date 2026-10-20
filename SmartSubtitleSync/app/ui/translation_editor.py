"""步骤②译文编辑器（设计 §2/§6.3）。

TranslationModel：读任务目录 output/<stem>_zh.json（段窗口+原文+译文），
编辑仅改译文；save() 写 output/input_zh.json（v2 compose-only 消费格式，
键为 0 基段 index）。重配音由对话框经 worker 调 run_step2，不重跑 ASR。
"""
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TranslationRow:
    index: int          # _zh.json 的 1 基段号
    t0: float
    t1: float
    text: str           # 原文（ASR）
    translation: str
    modified: bool = False


class TranslationModel:
    def __init__(self, task_dir: Path):
        self.task_dir = Path(task_dir)
        self.segments: list[TranslationRow] = []
        self._zh_json: Path | None = None
        self._raw_rows: list[dict] = []
        self._load()

    def _load(self):
        hits = [p for p in (self.task_dir / "output").glob("*_zh.json")
                if "_original" not in p.name]
        if not hits:
            raise ValueError(
                f"{self.task_dir / 'output'} 下没有 *_zh.json——需先完成步骤①")
        self._zh_json = max(hits, key=lambda p: p.stat().st_mtime)
        try:
            rows = json.loads(self._zh_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError as ex:
            raise ValueError(f"{self._zh_json.name} 不是合法 JSON: {ex}") from ex
        if not isinstance(rows, list):
            raise ValueError(
                f"{self._zh_json.name} 不是分段列表（可能被改写成了字典格式；"
                f"compose-only 需要 [{ {}} 段对象] 列表，请从任务快照恢复）")
        self._raw_rows = rows
        self.segments = [
            TranslationRow(int(r["index"]), float(r["start"]), float(r["end"]),
                           r.get("text") or "", r.get("translation") or "")
            for r in rows]

    def edit(self, index: int, new_text: str):
        for s in self.segments:
            if s.index == index:
                if new_text != s.translation:
                    s.translation = new_text
                    s.modified = True
                return
        raise KeyError(f"段 {index} 不存在")

    def save(self) -> Path:
        """写回加载的 _zh.json 元数据文件（compose-only 的输入）。

        v2 compose-only 期望分段列表：仅更新各段 translation，
        index/start/end/text/tts_* 等字段原样保留。
        """
        by_index = {s.index: s for s in self.segments}
        rows = []
        for raw in self._raw_rows:
            row = dict(raw)
            s = by_index.get(int(row.get("index", 0)))
            if s is not None:
                row["translation"] = s.translation
            rows.append(row)
        path = self._zh_json
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                        encoding="utf-8")
        return path


def _build_dialog():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (QDialog, QHBoxLayout, QHeaderView,
                                   QMessageBox, QPushButton, QTableWidget,
                                   QTableWidgetItem, QVBoxLayout)

    class TranslationEditorDialog(QDialog):
        """4 列：时间/原文/译文/状态；译文可编辑；保存并重新配音。"""

        def __init__(self, model: TranslationModel, parent=None,
                     recompose_fn=None):
            super().__init__(parent)
            self.model = model
            self.recompose_fn = recompose_fn
            self.setWindowTitle(f"译文编辑器 — {model.task_dir.name}")
            self.resize(820, 520)
            lay = QVBoxLayout(self)
            self.table = QTableWidget(0, 4)
            self.table.setHorizontalHeaderLabels(["时间", "原文", "译文", "状态"])
            self.table.horizontalHeader().setSectionResizeMode(
                2, QHeaderView.Stretch)
            lay.addWidget(self.table)
            btns = QHBoxLayout()
            self.save_btn = QPushButton("保存译文")
            self.recompose_btn = QPushButton("保存并重新配音（步骤②）")
            self.close_btn = QPushButton("关闭")
            for b in (self.save_btn, self.recompose_btn, self.close_btn):
                btns.addWidget(b)
            lay.addLayout(btns)
            self.close_btn.clicked.connect(self.accept)
            self.save_btn.clicked.connect(self._save)
            self.recompose_btn.clicked.connect(self._recompose)
            self.table.itemChanged.connect(self._on_changed)
            self._reload()

        def _reload(self):
            self.table.blockSignals(True)
            self.table.setRowCount(len(self.model.segments))
            for r, s in enumerate(self.model.segments):
                vals = [f"{s.t0:.1f}-{s.t1:.1f}", s.text, s.translation,
                        "已改" if s.modified else ""]
                for col, v in enumerate(vals):
                    it = QTableWidgetItem(v)
                    if col != 2:
                        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(r, col, it)
            self.table.blockSignals(False)

        def _on_changed(self, item):
            if item.column() != 2:
                return
            idx = self.model.segments[item.row()].index
            self.model.edit(idx, item.text())
            self.table.item(item.row(), 3).setText("已改")

        def _save(self):
            try:
                path = self.model.save()
            except Exception as ex:
                QMessageBox.critical(self, "保存失败", str(ex))
                return
            QMessageBox.information(self, "已保存", f"译文已写入:\n{path}")

        def _recompose(self):
            self.model.save()
            if self.recompose_fn is None:
                from app.core.workflow.v2_runner import run_step2
                from app.ui.workflow_window import WorkflowWorker
                worker = WorkflowWorker(
                    lambda p, c, log=None: {"video": run_step2(
                        self.model.task_dir, cancel=c, on_line=log)})
                worker.finished_ok.connect(
                    lambda r: QMessageBox.information(
                        self, "完成", f"重配音完成:\n{r.get('video')}"))
                worker.failed.connect(
                    lambda m: QMessageBox.critical(self, "重配音失败", m))
                worker.start()
                return
            self.recompose_fn(self.model.task_dir)

    return TranslationEditorDialog


_dialog_cls = None


def get_dialog_class():
    global _dialog_cls
    if _dialog_cls is None:
        _dialog_cls = _build_dialog()
    return _dialog_cls
