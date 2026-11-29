"""v2 子进程 stdout → 进度分数的解析（步骤①②进度条数据源）。

阶段标记 `Step k/N` 占 [(k-1)/N, k/N) 区间；yt-dlp `[download] p%` 行在
当前区间内细分（下载发生在 Step 1/6 之前，天然落入第一区间）。
单调递增：只上报不回退的分数，成功收尾时上报 1.0。
"""
from __future__ import annotations

import re

_STAGE = re.compile(r"Step\s+(\d+)\s*/\s*(\d+)")
_DOWNLOAD = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
# download_service 的自定义下载行（"  ⬇ Downloading... 45%"）
_DL_CUSTOM = re.compile(r"Downloading\.\.\.\s*(\d+(?:\.\d+)?)%")
# TTS 逐段进度（edge_tts.synthesize 每完成一段输出）：Phase 1（TTS k/N）
# 占当前阶段区间前半，Phase 2 变速重录（TTS2 j/M）占后半，保证单调
_TTS = re.compile(r"\bTTS\s+(\d+)\s*/\s*(\d+)")
_TTS2 = re.compile(r"\bTTS2\s+(\d+)\s*/\s*(\d+)")


class StdoutProgressTracker:
    def __init__(self, stages: int = 6):
        # v2 管线固定 6 阶段；yt-dlp 下载行出现在 Step 1/6 之前，预置第一区间承接
        self._floor = 0.0
        self._ceil = 1.0 / max(1, stages)
        self._last = 0.0      # 已上报的最大值（单调）

    def feed(self, line: str) -> float | None:
        """喂一行 stdout，返回应上报的进度（无新信息/回退时 None）。"""
        frac = None
        m = _STAGE.search(line)
        if m:
            k, n = int(m.group(1)), int(m.group(2))
            if n > 0 and 1 <= k <= n:
                self._floor = (k - 1) / n
                self._ceil = k / n
                frac = self._floor
        else:
            t2 = _TTS2.search(line)
            t = _TTS.search(line)
            d = _DOWNLOAD.search(line) or _DL_CUSTOM.search(line)
            w = self._ceil - self._floor
            if t2:
                k, n = int(t2.group(1)), int(t2.group(2))
                if n > 0 and k >= 1:
                    frac = self._floor + (0.5 + min(k, n) / n * 0.5) * w
            elif t:
                k, n = int(t.group(1)), int(t.group(2))
                if n > 0 and k >= 1:
                    frac = self._floor + min(k, n) / n * 0.5 * w
            elif d:
                frac = self._floor + float(d.group(1)) / 100.0 * w
        if frac is None or frac <= self._last + 1e-9:
            return None
        self._last = frac
        return frac

    def finish(self) -> float:
        self._last = 1.0
        return 1.0
