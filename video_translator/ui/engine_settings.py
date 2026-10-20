from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QComboBox,
    QSlider, QLabel, QGroupBox,
)
from PySide6.QtCore import Qt, Signal


class EngineSettings(QWidget):
    asr_changed = Signal(str)       # model name
    translator_changed = Signal(str) # engine name
    tts_changed = Signal(str)       # engine name
    voice_changed = Signal(str)     # voice name
    speed_changed = Signal(float)   # speed multiplier
    segment_min_changed = Signal(float)
    segment_max_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("settingsPanel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        # ASR Group
        asr_group = QGroupBox("ASR Engine")
        asr_layout = QVBoxLayout(asr_group)
        self._asr_combo = QComboBox()
        self._asr_combo.addItems(["large-v3-turbo", "large-v3"])
        asr_layout.addWidget(QLabel("Model"))
        asr_layout.addWidget(self._asr_combo)
        layout.addWidget(asr_group)

        # Translator Group
        trans_group = QGroupBox("Translator")
        trans_layout = QVBoxLayout(trans_group)
        self._trans_combo = QComboBox()
        self._trans_combo.addItems(["deepseek"])
        trans_layout.addWidget(QLabel("Engine"))
        trans_layout.addWidget(self._trans_combo)
        layout.addWidget(trans_group)

        # TTS Group
        tts_group = QGroupBox("TTS / Voice")
        tts_layout = QVBoxLayout(tts_group)
        self._tts_combo = QComboBox()
        self._tts_combo.addItems(["cosyvoice", "edge-tts"])
        self._voice_combo = QComboBox()
        self._voice_combo.addItems([
            "zh-female-1", "zh-female-2", "zh-male-1",
            "zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural",
        ])

        tts_layout.addWidget(QLabel("Engine"))
        tts_layout.addWidget(self._tts_combo)
        tts_layout.addWidget(QLabel("Voice"))
        tts_layout.addWidget(self._voice_combo)

        # Speed slider
        speed_layout = QHBoxLayout()
        speed_layout.addWidget(QLabel("Speed"))
        self._speed_label = QLabel("1.0x")
        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setRange(50, 200)  # 0.5x — 2.0x
        self._speed_slider.setValue(100)
        speed_layout.addWidget(self._speed_slider)
        speed_layout.addWidget(self._speed_label)
        tts_layout.addLayout(speed_layout)
        layout.addWidget(tts_group)

        # Segment Group
        seg_group = QGroupBox("Segment Duration")
        seg_layout = QVBoxLayout(seg_group)

        min_layout = QHBoxLayout()
        min_layout.addWidget(QLabel("Min"))
        self._min_label = QLabel("15s")
        self._min_slider = QSlider(Qt.Orientation.Horizontal)
        self._min_slider.setRange(5, 30)
        self._min_slider.setValue(15)
        min_layout.addWidget(self._min_slider)
        min_layout.addWidget(self._min_label)

        max_layout = QHBoxLayout()
        max_layout.addWidget(QLabel("Max"))
        self._max_label = QLabel("35s")
        self._max_slider = QSlider(Qt.Orientation.Horizontal)
        self._max_slider.setRange(15, 60)
        self._max_slider.setValue(35)
        max_layout.addWidget(self._max_slider)
        max_layout.addWidget(self._max_label)

        seg_layout.addLayout(min_layout)
        seg_layout.addLayout(max_layout)
        layout.addWidget(seg_group)

        layout.addStretch()

        self._asr_combo.currentTextChanged.connect(self.asr_changed)
        self._trans_combo.currentTextChanged.connect(self.translator_changed)
        self._tts_combo.currentTextChanged.connect(self.tts_changed)
        self._voice_combo.currentTextChanged.connect(self.voice_changed)
        self._speed_slider.valueChanged.connect(self._on_speed_changed)
        self._min_slider.valueChanged.connect(self._on_min_changed)
        self._max_slider.valueChanged.connect(self._on_max_changed)

    def _on_speed_changed(self, value: int) -> None:
        speed = value / 100.0
        self._speed_label.setText(f"{speed:.1f}x")
        self.speed_changed.emit(speed)

    def _on_min_changed(self, value: int) -> None:
        self._min_label.setText(f"{value}s")
        self.segment_min_changed.emit(float(value))

    def _on_max_changed(self, value: int) -> None:
        self._max_label.setText(f"{value}s")
        self.segment_max_changed.emit(float(value))

    def get_config(self) -> dict:
        return {
            "asr_model": self._asr_combo.currentText(),
            "translator": self._trans_combo.currentText(),
            "tts_engine": self._tts_combo.currentText(),
            "tts_voice": self._voice_combo.currentText(),
            "tts_speed": self._speed_slider.value() / 100.0,
            "segment_min": float(self._min_slider.value()),
            "segment_max": float(self._max_slider.value()),
        }
