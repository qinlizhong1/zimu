from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableView, QTextEdit,
    QPushButton, QLabel, QHeaderView, QAbstractItemView,
)
from PySide6.QtCore import Qt, QAbstractTableModel, QModelIndex, Signal
from video_translator.models.segment import SubtitleSegment


_SEGMENT_COLUMNS = ["#", "Start", "End", "Dur", "Original", "Translation"]


class SubtitleTableModel(QAbstractTableModel):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[SubtitleSegment] = []

    def set_segments(self, segments: list[SubtitleSegment]) -> None:
        self.beginResetModel()
        self._segments = segments
        self.endResetModel()

    def get_segments(self) -> list[SubtitleSegment]:
        return self._segments

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return len(self._segments)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return len(_SEGMENT_COLUMNS)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        seg = self._segments[index.row()]
        col = index.column()
        if col == 0:
            return seg.index + 1
        elif col == 1:
            return self._format_time(seg.start)
        elif col == 2:
            return self._format_time(seg.end)
        elif col == 3:
            return f"{seg.duration:.1f}s"
        elif col == 4:
            return seg.text[:60] + ("..." if len(seg.text) > 60 else "")
        elif col == 5:
            t = seg.translated_text or ""
            return t[:60] + ("..." if len(t) > 60 else "")
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return _SEGMENT_COLUMNS[section]
        return None

    def _format_time(self, seconds: float) -> str:
        m = int(seconds // 60)
        s = int(seconds % 60)
        ms = int((seconds % 1) * 1000)
        return f"{m:02d}:{s:02d}.{ms:03d}"


class SubtitleEditor(QWidget):
    segment_selected = Signal(int)  # emits segment index

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("editorPanel")

        self._model = SubtitleTableModel()

        self._table = QTableView()
        self._table.setModel(self._model)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setAlternatingRowColors(True)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self._table.setColumnWidth(0, 40)
        self._table.setColumnWidth(1, 80)
        self._table.setColumnWidth(2, 80)
        self._table.setColumnWidth(3, 50)

        self._table.selectionModel().selectionChanged.connect(self._on_selection_changed)

        self._label_original = QLabel("Original")
        self._label_original.setObjectName("sectionTitle")
        self._text_original = QTextEdit()
        self._text_original.setMaximumHeight(80)
        self._text_original.setPlaceholderText("Original subtitle text")

        self._label_translated = QLabel("Translation")
        self._label_translated.setObjectName("sectionTitle")
        self._text_translated = QTextEdit()
        self._text_translated.setMaximumHeight(80)
        self._text_translated.setPlaceholderText("Translated text")

        self._btn_save = QPushButton("Save Edit")
        self._btn_reset = QPushButton("Reset")

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(self._btn_reset)
        btn_layout.addWidget(self._btn_save)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self._table, stretch=3)
        layout.addWidget(self._label_original)
        layout.addWidget(self._text_original)
        layout.addWidget(self._label_translated)
        layout.addWidget(self._text_translated)
        layout.addLayout(btn_layout)

        self._btn_save.clicked.connect(self._save_current)
        self._btn_reset.clicked.connect(self._reset_current)
        self._current_index: int = -1

    def load_segments(self, segments: list[SubtitleSegment]) -> None:
        self._model.set_segments(segments)

    def get_segments(self) -> list[SubtitleSegment]:
        return self._model.get_segments()

    def _on_selection_changed(self) -> None:
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        self._current_index = idx
        seg = self._model._segments[idx]
        self._text_original.setPlainText(seg.text)
        self._text_translated.setPlainText(seg.translated_text or "")
        self.segment_selected.emit(idx)

    def _save_current(self) -> None:
        if self._current_index < 0:
            return
        seg = self._model._segments[self._current_index]
        if seg.locked:
            return
        new_original = self._text_original.toPlainText()
        new_translated = self._text_translated.toPlainText()
        if new_original != seg.text or new_translated != seg.translated_text:
            seg.text = new_original
            seg.translated_text = new_translated
            seg.edited_by_user = True
            self._model.dataChanged.emit(
                self._model.index(self._current_index, 4),
                self._model.index(self._current_index, 5),
            )

    def _reset_current(self) -> None:
        if self._current_index < 0:
            return
        seg = self._model._segments[self._current_index]
        self._text_original.setPlainText(seg.text)
        self._text_translated.setPlainText(seg.translated_text or "")
