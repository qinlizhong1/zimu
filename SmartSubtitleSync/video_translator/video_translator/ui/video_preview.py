from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtCore import QUrl, Qt
from pathlib import Path


class VideoPreview(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("videoPanel")

        self._player = QMediaPlayer()
        self._audio_output = QAudioOutput()
        self._player.setAudioOutput(self._audio_output)

        self._video_widget = QVideoWidget()
        self._player.setVideoOutput(self._video_widget)

        self._placeholder = QLabel("Drop video file here\nor use File → Import")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet("color: #555; font-size: 14px;")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._placeholder)
        layout.addWidget(self._video_widget)
        self._video_widget.hide()

        self.setAcceptDrops(True)

    def load_video(self, path: Path) -> None:
        self._player.setSource(QUrl.fromLocalFile(str(path)))
        self._placeholder.hide()
        self._video_widget.show()

    def play(self) -> None:
        self._player.play()

    def pause(self) -> None:
        self._player.pause()

    def seek(self, seconds: float) -> None:
        self._player.setPosition(int(seconds * 1000))

    @property
    def position(self) -> float:
        return self._player.position() / 1000.0

    @property
    def player(self) -> QMediaPlayer:
        return self._player
