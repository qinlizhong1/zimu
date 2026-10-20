"""Smoke tests for UI widgets — verify they can be created without crash."""
import os
import pytest

# PySide6 needs QApplication to exist before creating widgets
# QT_QPA_PLATFORM=offscreen avoids needing a display server
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app
    # Don't quit — other tests might still use it


from video_translator.models.segment import SubtitleSegment


class TestUIWidgets:
    def test_video_preview_creation(self, qapp):
        from video_translator.ui.video_preview import VideoPreview
        w = VideoPreview()
        assert w is not None
        w.deleteLater()

    def test_subtitle_editor_creation(self, qapp):
        from video_translator.ui.subtitle_editor import SubtitleEditor
        w = SubtitleEditor()
        segments = [
            SubtitleSegment(index=0, start=0.0, end=15.0, text="Hello", translated_text="nihao"),
            SubtitleSegment(index=1, start=15.0, end=30.0, text="World", translated_text="shijie"),
        ]
        w.load_segments(segments)
        loaded = w.get_segments()
        assert len(loaded) == 2
        assert loaded[0].text == "Hello"
        w.deleteLater()

    def test_subtitle_model(self):
        from video_translator.ui.subtitle_editor import SubtitleTableModel
        model = SubtitleTableModel()
        segments = [
            SubtitleSegment(index=0, start=0.0, end=5.0, text="A", translated_text="aa"),
            SubtitleSegment(index=1, start=5.0, end=10.0, text="B"),
        ]
        model.set_segments(segments)
        assert model.rowCount() == 2
        assert model.columnCount() == 6
        assert model.data(model.index(0, 0)) == 1
        assert model.data(model.index(0, 4)) == "A"
        assert model.data(model.index(0, 5)) == "aa"

    def test_timeline_creation(self, qapp):
        from video_translator.ui.timeline import TimelineWidget
        w = TimelineWidget()
        segments = [
            SubtitleSegment(index=0, start=0.0, end=10.0, text="First"),
            SubtitleSegment(index=1, start=10.0, end=25.0, text="Second"),
        ]
        w.set_segments(segments, total_duration=30.0)
        w.set_cursor(5.0)
        w.deleteLater()

    def test_control_bar_creation(self, qapp):
        from video_translator.ui.control_bar import ControlBar
        w = ControlBar()
        w.set_stages(["download", "transcribe", "translate", "synthesize", "export"])
        w.set_progress(0.5)
        w.set_status("Running")
        w.append_log("Test log message")
        w.set_idle()
        w.deleteLater()

    def test_engine_settings_creation(self, qapp):
        from video_translator.ui.engine_settings import EngineSettings
        w = EngineSettings()
        config = w.get_config()
        assert config["asr_model"] == "large-v3-turbo"
        assert config["tts_engine"] == "cosyvoice"
        assert config["tts_speed"] == 1.0
        w.deleteLater()
