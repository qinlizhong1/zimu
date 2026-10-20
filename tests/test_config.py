from video_translator.config.settings import AppSettings


class TestAppSettings:
    def test_defaults(self):
        settings = AppSettings()
        assert settings.asr.model == "large-v3-turbo"
        assert settings.segment.min_duration == 15
        assert settings.limits.process_pool_workers == 4

    def test_env_var_override(self, monkeypatch):
        monkeypatch.setenv("VIDEO_TRANSLATOR_ASR__MODEL", "large-v3")
        settings = AppSettings()
        assert settings.asr.model == "large-v3"

    def test_deepseek_config(self):
        settings = AppSettings()
        assert settings.engines.deepseek.base_url == "https://api.deepseek.com/v1"

    def test_subtitle_remove_original_subs_default(self):
        settings = AppSettings()
        assert settings.subtitle.remove_original_subs == "auto"
