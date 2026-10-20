import asyncio
from pathlib import Path
from video_translator.core.tts.base import TTSEngine
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult
from video_translator.utils.retry import async_retry
from loguru import logger


class EdgeTTSEngine(TTSEngine):
    def __init__(
        self,
        voice: str = "zh-CN-XiaoxiaoNeural",
        data_dir: Path | None = None,
        pronunciation_map: dict[str, str] | None = None,
        base_speed: float = 1.0,
        speed_up_limit: float = 1.25,
    ) -> None:
        self.voice = voice
        self._pron_map = pronunciation_map or {}
        self._base_speed = base_speed
        self._speed_up_limit = speed_up_limit
        base = data_dir or Path(".")
        self.output_dir = base / "tts"

    def _speed_to_rate(self, speed: float) -> str:
        """Convert speed multiplier (1.0=normal) to Edge-TTS rate string."""
        if speed == 1.0:
            return "+0%"
        pct = round((speed - 1.0) * 100)
        return f"{'+' if pct >= 0 else ''}{pct}%"

    def _pitch_to_hz(self, pitch: float) -> str:
        """Convert pitch offset to Edge-TTS pitch string."""
        if pitch == 0.0:
            return "+0Hz"
        return f"{'+' if pitch >= 0 else ''}{int(pitch)}Hz"

    @classmethod
    def _number_to_chinese(cls, n: int) -> str:
        """Convert an integer to Chinese numeral string."""
        digits_cn = "零一二三四五六七八九"
        if n < 10:
            return digits_cn[n]

        if n < 10000:
            units = ["", "十", "百", "千"]
            s = str(n)
            length = len(s)
            result = ""
            need_zero = False
            for i, ch in enumerate(s):
                d = int(ch)
                pos = length - i - 1
                if d == 0:
                    need_zero = True
                else:
                    if need_zero:
                        result += "零"
                        need_zero = False
                    if pos == 1 and d == 1 and not result:
                        result += "十"
                    else:
                        result += digits_cn[d] + units[pos]
            return result

        # >= 10000: split into 万 parts
        yi = n // 100000000
        wan = (n % 100000000) // 10000
        rem = n % 10000
        result = ""
        if yi > 0:
            result += cls._number_to_chinese(yi) + "亿"
        if wan > 0:
            if yi > 0 and wan < 1000:
                result += "零"
            result += cls._number_to_chinese(wan) + "万"
        if rem > 0:
            if (yi > 0 or wan > 0) and rem < 1000:
                result += "零"
            result += cls._number_to_chinese(rem)
        return result

    def _apply_pronunciation(self, text: str) -> str:
        """Replace words with homophone substitutions & fix fraction pronunciation."""
        import re
        # Replace longest keys first (before fraction regex, so e.g.
        # CSMA/CD → CSMA斜杠CD is not mis-parsed as a fraction).
        result = text
        for wrong in sorted(self._pron_map.keys(), key=len, reverse=True):
            result = result.replace(wrong, self._pron_map[wrong])
        # Convert "1/2" → "2分之1", "1/(n+1)" → "n+1分之1"
        result = re.sub(
            r'(\d+|[a-zA-Z]+)\s*/\s*\(?(\d+|[a-zA-Z]+(?:[+\-*]\d+)?)\)?',
            lambda m: f"{m.group(2)}分之{m.group(1)}",
            result,
        )
        _DIGIT_CN = {str(i): c for i, c in enumerate("零壹二三四五六七八九")}

        # Convert "20%" → "百分之20" before digit conversion
        result = re.sub(r'(\d+)%', r'百分之\1', result)
        # Convert remaining standalone "%" to "模" (modulo operator)
        result = result.replace("%", "模")
        # Convert "1999年" / "1999 年" → digit-by-digit Chinese
        result = re.sub(
            r'(\d{4})\s*年',
            lambda m: "".join(_DIGIT_CN[d] for d in m.group(1)) + "年",
            result,
        )
        # Convert "127.0.0.1" → digit-by-digit Chinese
        result = re.sub(
            r'(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})',
            lambda m: "点".join(
                "".join(_DIGIT_CN[d] for d in part)
                for part in m.groups()
            ),
            result,
        )
        # Replace "." between digits/Chinese with "点" (so Edge-TTS reads the dot)
        result = re.sub(r'(?<=[\d一-鿿])\.(?=[\d一-鿿])', '点', result)
        # Convert standalone digits to Chinese (after pronunciation map, so
        # generated 一/十 etc. aren't affected by earlier replacements).
        result = re.sub(
            r'(?<![a-zA-Z])\d+(?![a-zA-Z])',
            lambda m: self._number_to_chinese(int(m.group())),
            result,
        )
        return result

    @async_retry(max_retries=5, base_delay=3.0, max_delay=30.0, retry_on=(Exception,))
    async def _synthesize_one(
        self, text: str, output_path: Path, rate: str, pitch: str
    ) -> None:
        import edge_tts

        corrected = self._apply_pronunciation(text)
        communicate = edge_tts.Communicate(
            text=corrected,
            voice=self.voice,
            rate=rate,
            pitch=pitch,
        )
        await communicate.save(str(output_path))

    def _estimate_tts_duration(self, text: str) -> float:
        """Estimate TTS duration in seconds from character count (Chinese ~5.5 chars/s)."""
        return len(text) / 5.5

    def _calc_speed(self, seg: SubtitleSegment) -> float:
        """Calculate optimal speed to fit TTS within the subtitle window."""
        text = seg.translated_text or seg.text
        estimated = self._estimate_tts_duration(text)
        slot = seg.end - seg.start
        if slot <= 0:
            return 1.0
        ratio = estimated / slot

        # Ratio 0.85-0.95: TTS too short → slow DOWN (speed < 1.0) to spread audio
        if 0.85 <= ratio < 0.95:
            s = estimated / (slot * 0.95)
            return min(0.97, max(0.85, s))

        # Ratio 1.0-1.15: TTS too long → speed UP (speed > 1.0) to compress audio
        if 1.0 <= ratio < 1.15:
            s = estimated / (slot * 1.0)
            return max(1.03, min(1.15, s))

        return 1.0

    async def synthesize(
        self,
        segments: list[SubtitleSegment],
        voice: str = "default",
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> list[TTSResult]:
        if not segments:
            return []

        actual_voice = voice if voice != "default" else self.voice
        pitch_str = self._pitch_to_hz(pitch)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # ── Pass 1: synthesize at normal speed, measure actual duration ──
        results: list[TTSResult] = []
        semaphore = asyncio.Semaphore(3)

        async def synth_one(seg: SubtitleSegment, rate_str: str, out_path: Path) -> float:
            async with semaphore:
                await self._synthesize_one(
                    seg.translated_text or seg.text, out_path, rate_str, pitch_str,
                )
            return self._get_duration(out_path)

        # Phase 1: base speed for all segments
        base_rate = self._speed_to_rate(self._base_speed)
        tasks1 = []
        for seg in segments:
            out = self.output_dir / f"edge_tts_{seg.index:04d}.mp3"
            tasks1.append((seg, out, synth_one(seg, base_rate, out)))
        raw_results = await asyncio.gather(*[t[2] for t in tasks1])

        # Phase 2: re-synthesize segments that need speed adjustment
        adjustments = 0
        final_results = []
        phase2_tasks = []

        for i, (seg, out_path, normal_dur) in enumerate(zip(
            [t[0] for t in tasks1], [t[1] for t in tasks1], raw_results,
        )):
            slot = seg.end - seg.start
            # Ratio at base speed: compare to slot to decide if further adjustment needed
            ratio = normal_dur / slot if slot > 0 else 1.0
            new_speed = self._base_speed

            if speed != self._base_speed:
                new_speed = speed
            elif 0.85 <= ratio < 0.99:
                new_speed = min(0.99, max(0.85, normal_dur / (slot * 0.995)))
            elif 1.0 <= ratio < self._speed_up_limit:
                new_speed = max(1.03, min(self._speed_up_limit, normal_dur / (slot * 0.995)))

            if new_speed != 1.0:
                adj_rate = self._speed_to_rate(new_speed)
                adj_out = self.output_dir / f"edge_tts_{seg.index:04d}_adj.mp3"
                phase2_tasks.append((seg, adj_out, synth_one(seg, adj_rate, adj_out), new_speed, normal_dur))
                adjustments += 1
            else:
                final_results.append(TTSResult(
                    segment_index=seg.index, audio_path=out_path,
                    duration=round(normal_dur, 2), adjusted_dur=round(normal_dur, 2),
                    engine="edge-tts",
                ))

        if phase2_tasks:
            logger.info(f"  Re-synthesizing {len(phase2_tasks)} segments with adjusted speed")
            adj_results = await asyncio.gather(*[t[2] for t in phase2_tasks])
            for (seg, adj_out, _, new_speed, normal_dur), adj_dur in zip(phase2_tasks, adj_results):
                final_results.append(TTSResult(
                    segment_index=seg.index, audio_path=adj_out,
                    duration=round(normal_dur, 2), adjusted_dur=round(adj_dur, 2),
                    engine="edge-tts",
                ))

        final_results.sort(key=lambda r: r.segment_index)

        logger.info(
            f"Edge-TTS synthesis complete: {len(final_results)} segments, "
            f"{adjustments} adjusted"
        )
        return final_results

    def _get_duration(self, audio_path: Path) -> float:
        """Get audio duration using ffprobe, fallback to estimation."""
        try:
            from video_translator.utils.ffmpeg_utils import extract_audio_duration
            return extract_audio_duration(audio_path)
        except Exception:
            logger.warning(f"Could not get duration for {audio_path}, estimating")
            # Rough estimate: ~4 chars per second for Chinese
            return 0.0
