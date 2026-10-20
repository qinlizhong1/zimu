import asyncio
from pathlib import Path
from video_translator.core.tts.base import TTSEngine
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult
from video_translator.utils.retry import async_retry
from loguru import logger


class ChatTTSEngine(TTSEngine):
    def __init__(
        self,
        seed: int = 42,
        data_dir: Path | None = None,
    ) -> None:
        self._seed = seed
        self._chat = None
        base = data_dir or Path(".")
        self.output_dir = base / "tts"

    def _load_model(self) -> None:
        if self._chat is not None:
            return
        import os
        import torch
        import ChatTTS

        os.environ.setdefault("HTTP_PROXY", "http://127.0.0.1:7897")
        os.environ.setdefault("HTTPS_PROXY", "http://127.0.0.1:7897")
        os.environ.setdefault("HF_HOME", "/tmp/chattts_proxy")

        torch.manual_seed(self._seed)
        self._chat = ChatTTS.Chat()
        self._chat.load(source="huggingface")
        logger.info(f"ChatTTS loaded (seed={self._seed})")

    @async_retry(max_retries=3, base_delay=2.0, retry_on=(Exception,))
    async def _synthesize_one(
        self, text: str, output_path: Path,
    ) -> None:
        import torch
        import soundfile as sf

        self._load_model()
        torch.manual_seed(self._seed)

        wavs = await asyncio.to_thread(
            self._chat.infer, [text], use_decoder=True,
        )
        sf.write(str(output_path), wavs[0], 24000)

    async def synthesize(
        self,
        segments: list[SubtitleSegment],
        voice: str = "default",
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> list[TTSResult]:
        if not segments:
            return []

        self.output_dir.mkdir(parents=True, exist_ok=True)
        semaphore = asyncio.Semaphore(2)
        results: list[TTSResult] = []

        async def synth_one(seg: SubtitleSegment) -> TTSResult:
            text = seg.translated_text or seg.text
            out = self.output_dir / f"chattts_{seg.index:04d}.wav"
            async with semaphore:
                await self._synthesize_one(text, out)
            dur = self._get_duration(out)
            return TTSResult(
                segment_index=seg.index, audio_path=out,
                duration=round(dur, 2), adjusted_dur=round(dur, 2),
                engine="chattts",
            )

        tasks = [synth_one(seg) for seg in segments]
        results = await asyncio.gather(*tasks)
        results.sort(key=lambda r: r.segment_index)

        total_dur = sum(r.duration for r in results)
        logger.info(f"ChatTTS synthesis complete: {len(results)} segments, total: {total_dur:.1f}s")
        return results

    def _get_duration(self, audio_path: Path) -> float:
        try:
            from video_translator.utils.ffmpeg_utils import extract_audio_duration
            return extract_audio_duration(audio_path)
        except Exception:
            return 0.0
