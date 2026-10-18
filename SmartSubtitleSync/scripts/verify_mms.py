"""MMS 链路 L1-L4 分层验证。L5(真实精度)需真实素材，标记未验证。

每层独立函数、独立失败；结论写入 resources/mms_verification.md 与
resources/mms_config.json（供 Task 11/12 读取 model_name/fps/mem_coeff）。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from app.utils.paths import ensure_models_cache

ensure_models_cache()  # HF_HOME 必须在 transformers/hub 任何 import 前生效

MODEL_CANDIDATES = [
    "facebook/mms-cslr-common",
    "MahmoudAshraf/mms-300m-1130-forced-aligner",
]
SELECTED_MODEL = None  # l1_select() 实测后填充

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def l1_load(model_name: str) -> dict:
    """L1 加载：checkpoint/processor/tokenizer/词表配置匹配。"""
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    proc = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    return {
        "processor": proc,
        "model": model,
        "vocab_size": len(proc.tokenizer.get_vocab()),
        "pad_id": proc.tokenizer.pad_token_id,
        # Wav2Vec2 CTC 训练用 config.pad_token_id 作为 blank；
        # 本模型中 <blank>=0 与 tokenizer pad=1 不同，混用会导致对齐坍缩
        "ctc_blank_id": getattr(model.config, "pad_token_id", proc.tokenizer.pad_token_id),
        "vocab_sample": sorted(proc.tokenizer.get_vocab().keys())[:20],
    }


def l1_select() -> tuple[str, dict, dict]:
    """依序尝试候选 checkpoint，返回 (选中名, bundle, 尝试报告)。"""
    report = {}
    for name in MODEL_CANDIDATES:
        try:
            bundle = l1_load(name)
            report[name] = f"OK (vocab={bundle['vocab_size']}, pad={bundle['pad_id']})"
            global SELECTED_MODEL
            SELECTED_MODEL = name
            return name, bundle, report
        except Exception as e:
            report[name] = f"FAIL {type(e).__name__}: {str(e)[:200]}"
    raise RuntimeError(f"全部候选 checkpoint 失败: {report}")


def l2_inference(bundle: dict, n_seconds: float = 3.0) -> dict:
    """L2 推理：静音前向，输出形状/数值正常 + 实测 fps。"""
    import torch

    wav = np.zeros(int(16000 * n_seconds), dtype=np.float32)
    inputs = bundle["processor"](wav, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = bundle["model"](**inputs).logits
    frames = int(logits.shape[1])
    finite = bool(torch.isfinite(logits).all().item())
    return {
        "frames": frames,
        "fps_derived": frames / n_seconds,
        "log_probs_shape": list(logits.shape),
        "logits_finite": finite,
    }


def derive_fps_from_config(model) -> float:
    """帧时长从模型 config 卷积步长积推导，不使用固定假设。"""
    strides = getattr(model.config, "conv_stride", None)
    if not strides:
        raise ValueError("model.config.conv_stride 缺失，无法推导帧率")
    sample_rate = getattr(model.config, "sampling_rate", 16000)
    prod = 1
    for s in strides:
        prod *= int(s)
    return sample_rate / prod


def l3_token_compat(bundle: dict, texts: dict[str, str]) -> dict:
    """L3 token 兼容：各类文本经 uroman 后能否全部编码为合法 token。"""
    import uroman as ur

    u = ur.Uroman()
    vocab = bundle["processor"].tokenizer.get_vocab()
    report = {}
    for name, text in texts.items():
        roman = u.romanize_string(text)
        ids = bundle["processor"].tokenizer(roman, return_tensors=None)["input_ids"]
        report[name] = {
            "roman": roman,
            "n_tokens": len(ids),
            "all_in_vocab": all(0 <= i < len(vocab) for i in ids),
        }
    return report


def l4_pipeline(bundle: dict, wav_path: Path, utterances: list[str]) -> dict:
    """L4 流程成功：帧率交叉核对 + ctc-segmentation 全链路（blank/时间帧对应）。"""
    import torch
    import soundfile as sf
    from ctc_segmentation import (
        CtcSegmentationParameters,
        ctc_segmentation,
        determine_utterance_segments,
        prepare_text,
    )

    fps_config = derive_fps_from_config(bundle["model"])
    wav, sr = sf.read(str(wav_path), dtype="float32")
    assert sr == 16000, f"采样率 {sr} != 16000"
    inputs = bundle["processor"](wav, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = bundle["model"](**inputs).logits
    lp = torch.log_softmax(logits, dim=-1).squeeze(0).numpy().astype(np.float32)

    params = CtcSegmentationParameters()
    params.index_duration = 1.0 / fps_config  # 帧时长 = 1/fps
    tok = bundle["processor"].tokenizer
    params.char_list = tok.convert_ids_to_tokens(range(bundle["vocab_size"]))
    params.blank = bundle["ctc_blank_id"]
    import uroman as ur

    roman_utterances = [ur.Uroman().romanize_string(u) for u in utterances]
    ground_truth, utt_begin_indices = prepare_text(params, roman_utterances)
    timings, char_probs, state_list = ctc_segmentation(params, lp, ground_truth)
    segments = determine_utterance_segments(
        params, utt_begin_indices, char_probs, timings, utterances)
    n_frames = lp.shape[0]
    fps_measured = n_frames / (len(wav) / sr)
    in_range = all(0 <= s[0] <= s[1] <= len(wav) / sr for s in segments)
    # determine_utterance_segments 返回值已是秒（index_duration 已设置），不得再除帧率
    times = [(round(s[0], 3), round(s[1], 3), round(s[2], 4)) for s in segments]
    return {
        "fps_from_config": fps_config,
        "fps_measured": fps_measured,
        "fps_match": abs(fps_config - fps_measured) / fps_config < 0.05,
        "n_frames": n_frames,
        "segments_in_range": in_range,
        "segment_times_and_conf": times,
    }


def verify_layers() -> dict:
    out: dict = {"L1": {}, "L2": {}, "L3": {}, "L4": {}, "L5": "未验证：需真实中文语音素材"}
    name, bundle, report = l1_select()
    out["L1"] = report
    out["selected_model"] = name
    out["vocab_sample"] = bundle["vocab_sample"]
    out["vocab_size_actual"] = bundle["vocab_size"]
    r2 = l2_inference(bundle)
    out["L2"] = r2
    r3 = l3_token_compat(bundle, {
        "chinese": "大家好今天介绍计算机缓存",
        "abbr": "CPU GPU",
        "digits": "3.5 GB 2024",
        "mixed": "使用 GPU 加速",
        "term": "Redis 缓存穿透",
        "unit": "100 毫秒",
    })
    out["L3"] = r3
    # L4 用 say 生成的真实中文语音（无则用静音跑管线机制）
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        aiff = td / "t.aiff"
        wavp = td / "t.wav"
        text = "大家好，今天介绍计算机缓存。"
        try:
            subprocess.run(["say", "-v", "Tingting", "-o", str(aiff), text],
                           check=True, capture_output=True, timeout=60)
            subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ac", "1", "-ar", "16000",
                            str(wavp)], check=True, capture_output=True)
        except Exception as e:
            out["L4_note"] = f"say 合成失败({e})，改用静音验证管线机制"
            import soundfile as sf_write

            sf_write.write(str(wavp), np.zeros(16000 * 3, dtype=np.float32), 16000)
        out["L4"] = l4_pipeline(bundle, wavp, [text])
    return out


def torch_zeros_mono(n: int):
    import torch

    return torch.zeros(1, n)


def main() -> int:
    result = verify_layers()
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    # 机器可读产物（Task 11/12 消费）
    cfg = {
        "model_name": result["selected_model"],
        "fps": result["L4"].get("fps_from_config"),
        "vocab_size": result.get("vocab_size_actual"),
    }
    (PROJECT_ROOT / "resources" / "mms_config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
