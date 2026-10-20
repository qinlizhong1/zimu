from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QPushButton, QProgressBar,
    QTextEdit, QLabel, QComboBox,
)
from PySide6.QtCore import Signal


class ControlBar(QWidget):
    start_clicked = Signal()
    pause_clicked = Signal()
    restart_clicked = Signal(str)  # stage name

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("controlBar")

        self._btn_start = QPushButton("Start")
        self._btn_pause = QPushButton("Pause")
        self._btn_pause.setEnabled(False)

        self._restart_combo = QComboBox()
        self._restart_combo.addItem("Restart from...", "")
        self._restart_combo.setMinimumWidth(160)
        self._btn_restart = QPushButton("Go")
        self._btn_restart.setEnabled(False)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)

        self._status_label = QLabel("Ready")
        self._status_label.setStyleSheet("color: #888;")

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(60)
        self._log.setPlaceholderText("Log output...")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.addWidget(self._btn_start)
        layout.addWidget(self._btn_pause)
        layout.addWidget(self._restart_combo)
        layout.addWidget(self._btn_restart)
        layout.addWidget(self._progress, stretch=2)
        layout.addWidget(self._status_label)
        layout.addWidget(self._log, stretch=1)

        self._btn_start.clicked.connect(self._on_start)
        self._btn_pause.clicked.connect(self.pause_clicked)
        self._btn_restart.clicked.connect(self._on_restart)
        self._restart_combo.currentIndexChanged.connect(self._on_combo_changed)

    def _on_start(self) -> None:
        self._btn_start.setEnabled(False)
        self._btn_pause.setEnabled(True)
        self._status_label.setText("Running...")
        self.start_clicked.emit()

    def _on_restart(self) -> None:
        stage = self._restart_combo.currentData()
        if stage:
            self.restart_clicked.emit(stage)

    def _on_combo_changed(self, idx: int) -> None:
        self._btn_restart.setEnabled(idx > 0)

    def set_stages(self, stages: list[str]) -> None:
        self._restart_combo.clear()
        self._restart_combo.addItem("Restart from...", "")
        for s in stages:
            self._restart_combo.addItem(s, s)

    def set_progress(self, value: float) -> None:
        self._progress.setValue(int(value * 100))

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def append_log(self, text: str) -> None:
        self._log.append(text)

    def set_idle(self) -> None:
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False)
        self._status_label.setText("Ready")
        self._progress.setValue(0)
