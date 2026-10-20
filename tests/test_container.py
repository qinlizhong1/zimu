from video_translator.app.container import PluginRegistry
from video_translator.core.translator.base import Translator
from video_translator.models.segment import SubtitleSegment


class FakeTranslator(Translator):
    async def translate_batch(self, segments, **kwargs): return segments

class AnotherTranslator(Translator):
    async def translate_batch(self, segments, **kwargs): return segments


class TestPluginRegistry:
    def test_register_and_get(self):
        registry = PluginRegistry()
        registry.register(Translator, "fake", FakeTranslator)
        assert registry.get(Translator, "fake") is FakeTranslator

    def test_get_nonexistent(self):
        registry = PluginRegistry()
        assert registry.get(Translator, "nonexistent") is None

    def test_list_registered(self):
        registry = PluginRegistry()
        registry.register(Translator, "fake", FakeTranslator)
        registry.register(Translator, "another", AnotherTranslator)
        assert set(registry.list_names(Translator)) == {"fake", "another"}

    def test_default(self):
        registry = PluginRegistry()
        registry.register(Translator, "fake", FakeTranslator, default=True)
        registry.register(Translator, "another", AnotherTranslator)
        assert registry.get_default(Translator) is FakeTranslator
