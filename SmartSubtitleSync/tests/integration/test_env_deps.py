from scripts.verify_env import check_imports


def test_all_deps_importable():
    info = check_imports()
    for key in ["torch", "torchaudio", "transformers", "uroman",
                "ctc_segmentation", "faster_whisper", "ctranslate2"]:
        assert not info.get(key, "missing").startswith("unavailable"), f"{key} 不可用: {info.get(key)}"
        assert info[key] not in (None, "unknown"), f"{key} 版本缺失"
    assert info["machine"] == "arm64"
