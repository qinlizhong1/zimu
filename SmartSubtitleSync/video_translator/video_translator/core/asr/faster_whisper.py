import math
import warnings
from pathlib import Path
from video_translator.core.asr.base import ASREngine
from video_translator.models.segment import RawSegment
from loguru import logger


class FasterWhisperEngine(ASREngine):
    def __init__(
        self,
        model_size: str = "large-v3-turbo",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_size

    def _load_model(self):
        if self._model is None:
            warnings.filterwarnings("ignore", message=".*encountered in matmul")
            from faster_whisper import WhisperModel

            device = self._device
            compute_type = self._compute_type
            if device == "cpu" and compute_type == "int8":
                compute_type = "int8"
            elif device == "cpu":
                compute_type = "int8"

            logger.info(f"Loading Faster-Whisper model: {self._model_size} "
                        f"(device={device}, compute_type={compute_type})")
            self._model = WhisperModel(
                self._model_size, device=device, compute_type=compute_type
            )
            logger.info(f"Model {self._model_size} loaded successfully")

    async def transcribe(
        self, audio_path: Path, language: str = "en"
    ) -> list[RawSegment]:
        self._load_model()

        logger.info(f"Transcribing {audio_path} (language={language})")

        segments, info = self._model.transcribe(
            str(audio_path),
            language=language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,  # 重复幻觉上游根因（8036 类）
        )

        logger.info(f"Detected language: {info.language} "
                     f"(probability: {info.language_probability:.2f})")

        results = []
        for seg in segments:
            if seg.end <= seg.start:
                # VAD 边界偶发零/负时长行：RawSegment 校验会直接崩整轮，丢弃
                continue
            results.append(RawSegment(
                start=round(seg.start, 3),
                end=round(seg.end, 3),
                text=seg.text.strip(),
                confidence=round(math.exp(min(seg.avg_logprob, 0)), 3) if hasattr(seg, 'avg_logprob') else 0.0,
            ))

        logger.info(f"Transcription complete: {len(results)} segments, "
                     f"duration: {results[-1].end:.1f}s" if results else "0 segments")

        return results
