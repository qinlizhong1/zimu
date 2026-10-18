# -*- coding: utf-8 -*-
"""生成合成测试媒体对（spec §14.2）：say 中文 TTS + ffmpeg 合成 mp4。

无中文语音时打印明确原因并以退出码 2 结束。
用法: python scripts/generate_test_media.py <out_dir> <text> [--name n]
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("text")
    ap.add_argument("--name", default="sample")
    args = ap.parse_args()

    if shutil.which("say") is None:
        print("错误: 系统无 say 命令（需要 macOS 中文语音）", file=sys.stderr)
        return 2
    try:
        subprocess.run(["say", "-v", "Tingting", "-o", "/tmp/_probe.aiff", "测"],
                       check=True, capture_output=True, timeout=60)
    except Exception as ex:
        print(f"错误: say/Tingting 中文语音不可用: {ex}\n"
              f"请在 系统设置→辅助功能→朗读内容 添加中文语音后重试",
              file=sys.stderr)
        return 2

    from tests.conftest import generate_synth_pair

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    video, script = generate_synth_pair(out, args.text)
    target_v = out / f"{args.name}.mp4"
    target_s = out / f"{args.name}.txt"
    video.replace(target_v)
    script.replace(target_s)
    print(f"生成: {target_v}\n讲稿: {target_s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
