import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_CACHE_DIR = PROJECT_ROOT / "models_cache"


def ensure_models_cache() -> None:
    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODELS_CACHE_DIR))
