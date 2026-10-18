"""环境自检：输出各依赖实测版本与平台信息，任一失败非零退出。"""
import json
import platform
import sys
from importlib.metadata import PackageNotFoundError, version as dist_version

# 模块名 -> PyPI 发行名（importlib.metadata 用发行名查版本）
DIST_NAMES = {
    "faster_whisper": "faster-whisper",
    "ctc_segmentation": "ctc-segmentation",
}


def check_imports() -> dict[str, str]:
    out = {"python": platform.python_version(), "machine": platform.machine()}
    for mod in [
        "numpy",
        "psutil",
        "torch",
        "torchaudio",
        "transformers",
        "uroman",
        "ctc_segmentation",
        "faster_whisper",
        "ctranslate2",
    ]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", None)
            if not ver:
                ver = dist_version(DIST_NAMES.get(mod, mod))
            out[mod] = ver
        except Exception as e:  # 依赖缺失属于环境结论，不是程序崩溃
            out[mod] = f"unavailable: {type(e).__name__}: {e}"
    try:
        import torch

        out["torch_mps_available"] = str(torch.backends.mps.is_available())
    except Exception as e:
        out["torch_mps_available"] = f"unavailable: {e}"
    try:
        import PySide6

        out["PySide6"] = PySide6.__version__
    except Exception as e:
        out["PySide6"] = f"unavailable: {type(e).__name__}: {e}"
    return out


def main() -> int:
    info = check_imports()
    print(json.dumps(info, indent=2, ensure_ascii=False))
    core = ["torch", "torchaudio", "transformers", "uroman",
            "ctc_segmentation", "faster_whisper", "ctranslate2", "numpy", "psutil"]
    failed = [k for k in core if info.get(k, "").startswith("unavailable")]
    if failed:
        print(f"核心依赖不可用: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
