from pathlib import Path
from PySide6.QtWidgets import (
    QMainWindow, QSplitter, QMenuBar, QMenu, QFileDialog, QMessageBox,
    QWidget, QVBoxLayout,
)
from PySide6.QtCore import Qt, Signal

from video_translator.ui.video_preview import VideoPreview
from video_translator.ui.subtitle_editor import SubtitleEditor
from video_translator.ui.timeline import TimelineWidget
from video_translator.ui.control_bar import ControlBar
from video_translator.ui.engine_settings import EngineSettings
from video_translator.models.segment import SubtitleSegment


class MainWindow(QMainWindow):
    # Pipeline signals
    start_requested = Signal()
    pause_requested = Signal()
    restart_from_stage = Signal(str)
    file_imported = Signal(Path)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Video Translator")
        self.resize(1280, 800)
        self.setMinimumSize(960, 600)

        self._setup_menu()
        self._setup_ui()
        self._connect_signals()
        self._load_stylesheet()

    def _setup_menu(self) -> None:
        menubar = self.menuBar()

        file_menu = menubar.addMenu("File")
        file_menu.addAction("Import Video...", self._on_import, "Ctrl+O")
        file_menu.addAction("Export SRT...", self._on_export_srt, "Ctrl+E")
        file_menu.addSeparator()
        file_menu.addAction("Quit", self.close, "Ctrl+Q")

        help_menu = menubar.addMenu("Help")
        help_menu.addAction("About", self._on_about)

    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)

        # Main horizontal splitter: left=video, right=editor+settings
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.video_preview = VideoPreview()
        main_splitter.addWidget(self.video_preview)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        self.subtitle_editor = SubtitleEditor()
        right_layout.addWidget(self.subtitle_editor, stretch=2)

        self.engine_settings = EngineSettings()
        right_layout.addWidget(self.engine_settings, stretch=1)

        main_splitter.addWidget(right_panel)
        main_splitter.setSizes([700, 500])

        root_layout.addWidget(main_splitter, stretch=3)

        # Bottom: timeline
        self.timeline = TimelineWidget()
        root_layout.addWidget(self.timeline, stretch=1)

        # Bottom: control bar
        self.control_bar = ControlBar()
        root_layout.addWidget(self.control_bar)

    def _connect_signals(self) -> None:
        # Forward pipeline signals
        self.control_bar.start_clicked.connect(self.start_requested)
        self.control_bar.pause_clicked.connect(self.pause_requested)
        self.control_bar.restart_clicked.connect(self.restart_from_stage)

        # Timeline ↔ Video
        self.timeline.seek_requested.connect(self.video_preview.seek)
        self.timeline.segment_clicked.connect(self._select_editor_row)

        # Video position → Timeline cursor
        self.video_preview.player.positionChanged.connect(
            lambda pos: self.timeline.set_cursor(pos / 1000.0)
        )

    def _load_stylesheet(self) -> None:
        qss_path = Path(__file__).parent / "styles" / "modern.qss"
        if qss_path.exists():
            self.setStyleSheet(qss_path.read_text())

    def _on_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Video", "",
            "Videos (*.mp4 *.mov *.mkv *.avi *.flv);;All Files (*)",
        )
        if path:
            video_path = Path(path)
            self.video_preview.load_video(video_path)
            self.control_bar.append_log(f"Loaded: {video_path.name}")
            self.file_imported.emit(video_path)

    def _on_export_srt(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Subtitles", "subtitles.srt", "SRT Files (*.srt)",
        )
        if path:
            from video_translator.core.subtitle.parser import export_srt
            segments = self.subtitle_editor.get_segments()
            export_srt(segments, Path(path))
            self.control_bar.append_log(f"Exported SRT: {path}")

    def _on_about(self) -> None:
        QMessageBox.about(
            self, "About Video Translator",
            "Video Translator v0.1.0\n\n"
            "English→Chinese video translation with AI dubbing.\n"
            "ASR: Faster-Whisper | Translation: DeepSeek\n"
            "TTS: CosyVoice / Edge-TTS",
        )

    def _select_editor_row(self, index: int) -> None:
        self.subtitle_editor._table.selectRow(index)

    def load_segments(self, segments: list[SubtitleSegment]) -> None:
        self.subtitle_editor.load_segments(segments)
        self.timeline.set_segments(segments)

    def get_segments(self) -> list[SubtitleSegment]:
        return self.subtitle_editor.get_segments()

    def set_progress(self, value: float) -> None:
        self.control_bar.set_progress(value)

    def set_status(self, text: str) -> None:
        self.control_bar.set_status(text)

    def append_log(self, text: str) -> None:
        self.control_bar.append_log(text)

    def set_stages(self, stages: list[str]) -> None:
        self.control_bar.set_stages(stages)

    def set_idle(self) -> None:
        self.control_bar.set_idle()
