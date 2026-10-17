from app.utils import paths


def test_package_importable():
    import app.core, app.models, app.ui, app.utils  # noqa
    assert paths.PROJECT_ROOT.name == "SmartSubtitleSync"


def test_models_cache_env(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    paths.ensure_models_cache()
    assert paths.MODELS_CACHE_DIR.is_dir()
    import os
    assert os.environ["HF_HOME"] == str(paths.MODELS_CACHE_DIR)
