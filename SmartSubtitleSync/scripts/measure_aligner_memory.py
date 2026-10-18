"""ctc-segmentation DP 内存模型实测。

用合成 log-probs 矩阵（随机、归一化）直接驱动 ctc_segmentation，
不依赖模型推理，隔离测量对齐算法本身的内存与耗时。
输出表格：时长, chars, states, frames, vocab, est_lp_bytes, peak_rss_delta_mb, elapsed_s
实测系数写入 resources/mms_config.json 的 mem_coeff 字段。
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
from ctc_segmentation import CtcSegmentationParameters, ctc_segmentation, prepare_token_list

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FPS = 50.0  # 与 mms_config.fps 一致（Task 3 验证值）


class RssSampler:
    def __init__(self, interval: float = 0.02):
        self.interval = interval
        self.proc = psutil.Process()
        self.peak = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


def make_lp(frames: int, vocab: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lp = rng.random((frames, vocab), dtype=np.float32)
    lp /= lp.sum(axis=1, keepdims=True)
    return np.log(lp, dtype=np.float32)


def measure_one(minutes: float, chars_per_sec: float, vocab: int) -> dict:
    frames = int(minutes * 60 * FPS)
    n_chars = int(minutes * 60 * chars_per_sec)
    config = CtcSegmentationParameters()
    config.blank = 0
    config.index_duration = 1.0 / FPS
    config.char_list = [str(i) for i in range(vocab)]  # 回溯需要 char_list 映射
    # 合成 ground truth：随机 token id 序列（真实分布无关紧要，只测内存/耗时）
    rng = np.random.default_rng(11)
    token_ids = rng.integers(1, vocab, size=n_chars)
    # 按约 15 字一组模拟"句"：prepare_token_list 需要 list[np.array]
    utts = [token_ids[i:i + 15] for i in range(0, len(token_ids), 15)]
    ground_truth, utt_begin_indices = prepare_token_list(config, utts)
    states = len(ground_truth)
    lp = make_lp(frames, vocab)
    est_lp_mb = frames * vocab * 4 / 1e6
    est_table_mb = states * min(config.min_window_size, frames) * 4 / 1e6

    t0 = time.monotonic()
    with RssSampler() as sampler:
        base = sampler.proc.memory_info().rss
        timings, char_probs, state_list = ctc_segmentation(config, lp, ground_truth)
        peak_delta_mb = (sampler.peak - base) / 1e6
    elapsed = time.monotonic() - t0
    del lp, timings, char_probs, state_list
    return {
        "minutes": minutes, "chars": n_chars, "states": states, "frames": frames,
        "vocab": vocab, "est_lp_mb": round(est_lp_mb, 1),
        "est_table_mb": round(est_table_mb, 1),
        "peak_rss_delta_mb": round(peak_delta_mb, 1),
        "elapsed_s": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=None, help="词表大小（默认读 mms_config.json）")
    ap.add_argument("--minutes", type=float, nargs="+", default=[1, 5, 15])
    args = ap.parse_args()

    vocab = args.vocab
    if vocab is None:
        cfg_path = PROJECT_ROOT / "resources" / "mms_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        vocab = cfg.get("vocab_size", 10032)

    rows = []
    for m in args.minutes:
        print(f"测量 {m} 分钟 …", flush=True)
        rows.append(measure_one(m, chars_per_sec=3.5, vocab=vocab))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    header = "minutes,chars,states,frames,vocab,est_lp_mb,est_table_mb,peak_rss_delta_mb,elapsed_s"
    print("\n" + header)
    for r in rows:
        print(",".join(str(r[k]) for k in header.split(",")))

    # 实测系数：peak / (states*frames) —— 若窗口化成立则该系数随时长缩小，
    # 真正主导项是 lp 全量 RAM 副本，记录两者供 decide_route 使用
    cfg_path = PROJECT_ROOT / "resources" / "mms_config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    cfg["mem_measurements"] = rows
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
