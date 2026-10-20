from PySide6.QtWidgets import QWidget, QHBoxLayout
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter, QColor, QBrush, QPen, QFont
from video_translator.models.segment import SubtitleSegment


class TimelineWidget(QWidget):
    seek_requested = Signal(float)  # seconds
    segment_clicked = Signal(int)   # segment index

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("videoPanel")
        self._segments: list[SubtitleSegment] = []
        self._total_duration: float = 60.0
        self._cursor_pos: float = 0.0
        self._colors = [
            QColor("#533483"), QColor("#00b4d8"), QColor("#e94560"),
            QColor("#4caf50"), QColor("#ff9800"),
        ]
        self.setMinimumHeight(80)
        self.setMouseTracking(True)

    def set_segments(self, segments: list[SubtitleSegment], total_duration: float = 0) -> None:
        self._segments = segments
        if total_duration > 0:
            self._total_duration = total_duration
        elif segments:
            self._total_duration = max(s.end for s in segments) + 5
        self.update()

    def set_cursor(self, seconds: float) -> None:
        self._cursor_pos = seconds
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        margin = 10

        # Background
        painter.fillRect(0, 0, w, h, QColor("#16213e"))

        # Time scale
        pen = QPen(QColor("#555"), 1)
        painter.setPen(pen)
        font = QFont()
        font.setPixelSize(10)
        painter.setFont(font)

        track_y = h // 2
        painter.drawLine(margin, track_y, w - margin, track_y)

        # Draw segments
        seg_h = 20
        for i, seg in enumerate(self._segments):
            x1 = margin + int((seg.start / self._total_duration) * (w - 2 * margin))
            x2 = margin + int((seg.end / self._total_duration) * (w - 2 * margin))
            color = self._colors[i % len(self._colors)]
            painter.fillRect(x1, track_y - seg_h // 2, max(x2 - x1, 4), seg_h, QBrush(color))

            # Label
            label = f"#{seg.index + 1}"
            text_w = painter.fontMetrics().horizontalAdvance(label)
            if x2 - x1 > text_w + 4:
                painter.setPen(QPen(Qt.GlobalColor.white))
                painter.drawText(x1 + 2, track_y + 4, label)

        # Cursor
        cursor_x = margin + int((self._cursor_pos / self._total_duration) * (w - 2 * margin))
        painter.setPen(QPen(QColor("#e94560"), 2))
        painter.drawLine(cursor_x, track_y - seg_h, cursor_x, track_y + seg_h)

        # Time labels
        painter.setPen(QPen(QColor("#888")))
        for i in range(int(self._total_duration // 10) + 1):
            t = i * 10
            x = margin + int((t / self._total_duration) * (w - 2 * margin))
            painter.drawText(x - 12, h - 5, f"{t//60}:{t%60:02d}")
            painter.drawLine(x, h - 15, x, h - 12)

        painter.end()

    def mousePressEvent(self, event) -> None:
        w = self.width()
        margin = 10
        x = event.position().x()
        ratio = (x - margin) / (w - 2 * margin)
        seconds = ratio * self._total_duration

        # Check if clicked on a segment
        for i, seg in enumerate(self._segments):
            if seg.start <= seconds <= seg.end:
                self.segment_clicked.emit(i)
                return

        self.seek_requested.emit(max(0, seconds))
