import asyncio
import pytest
from video_translator.core.asr.base import ASREngine
from video_translator.core.translator.base import Translator
from video_translator.core.tts.base import TTSEngine
from video_translator.core.exporter.base import VideoExporter


class TestPluginABCs:
    def test_asr_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            ASREngine()

    def test_translator_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            Translator()

    def test_tts_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            TTSEngine()

    def test_exporter_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            VideoExporter()

    def test_concrete_asr_subclass(self):
        class FakeASR(ASREngine):
            @property
            def model_name(self): return "fake"
            async def transcribe(self, audio_path, language="en"): return []

        engine = FakeASR()
        assert engine.model_name == "fake"

    def test_concrete_translator_subclass(self):
        from video_translator.models.segment import SubtitleSegment

        class FakeTranslator(Translator):
            async def translate_batch(self, segments, **kwargs):
                for s in segments:
                    s.translated_text = f"tr: {s.text}"
                return segments

        segs = [SubtitleSegment(index=0, start=0, end=10, text="hello")]
        result = asyncio.run(FakeTranslator().translate_batch(segs))
        assert result[0].translated_text == "tr: hello"
