import asyncio
import json
import os
import subprocess
from pathlib import Path
from video_translator.core.tts.base import TTSEngine
from video_translator.models.segment import SubtitleSegment
from video_translator.models.audio import TTSResult
from loguru import logger


class CosyVoiceUnavailable(Exception):
    """Raised when CosyVoice model is not installed or fails to load."""


def _check_conda_env(env_name: str) -> bool:
    """Check if a conda environment exists."""
    try:
        r = subprocess.run(
            ["conda", "run", "-n", env_name, "python", "--version"],
            capture_output=True, text=True, timeout=10,
        )
        return r.returncode == 0
    except Exception:
        return False


class CosyVoiceEngine(TTSEngine):
    def __init__(
        self,
        model_path: str = "~/.video_translator/models/cosyvoice",
        code_path: str = "",
        device: str = "cpu",
        conda_env: str = "cosyvoice",
        instruct_text: str = "",
        data_dir: Path | None = None,
        fallback_engine: TTSEngine | None = None,
    ) -> None:
        self._model_path = os.path.expanduser(model_path)
        self._code_path = code_path
        self._device = device
        self._conda_env = conda_env
        self._instruct = instruct_text or "成年男性，声音沉稳专业，语速适中，清晰有力"
        self._available = False
        self._sample_rate = 24000
        base = data_dir or Path(".")
        self.output_dir = base / "tts"
        self.fallback = fallback_engine

    def _check_available(self) -> bool:
        """Test if CosyVoice2 can be loaded in the conda environment."""
        if self._available:
            return True

        model_dir = Path(self._model_path)
        if not model_dir.exists():
            logger.error(f"CosyVoice model not found at {self._model_path}")
            return False

        if not _check_conda_env(self._conda_env):
            logger.error(f"Conda env '{self._conda_env}' not found")
            return False

        # Quick test: load model
        script = f"""
import sys
sys.path.insert(0, '{self._code_path}')
from cosyvoice.cli.cosyvoice import CosyVoice2
m = CosyVoice2('{self._model_path}', fp16=False)
print('COSYVOICE_OK', m.sample_rate)
"""
        try:
            r = subprocess.run(
                ["conda", "run", "-n", self._conda_env, "python", "-c", script],
                capture_output=True, text=True, timeout=60,
            )
            if "COSYVOICE_OK" in r.stdout:
                self._sample_rate = int(r.stdout.strip().split()[-1])
                self._available = True
                logger.info(f"CosyVoice2 available (sample_rate={self._sample_rate})")
                return True
            else:
                logger.error(f"CosyVoice test failed: {r.stderr[:200]}")
                return False
        except Exception as e:
            logger.error(f"CosyVoice test failed: {e}")
            return False

    async def synthesize(
        self,
        segments: list[SubtitleSegment],
        voice: str = "default",
        speed: float = 1.0,
        pitch: float = 0.0,
    ) -> list[TTSResult]:
        if not segments:
            return []

        if not self._check_available():
            if self.fallback:
                logger.warning("CosyVoice unavailable, falling back to Edge-TTS")
                return await self.fallback.synthesize(
                    segments, voice=voice, speed=speed, pitch=pitch,
                )
            raise CosyVoiceUnavailable("CosyVoice model not available and no fallback configured")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Synthesizing {len(segments)} segments with CosyVoice2 "
            f"(speed={speed})"
        )

        # Reference audio and prompt for zero-shot voice cloning
        prompt_text = "希望你以后能够做的比我还好呦。"
        prompt_wav = str(Path(self._model_path) / "prompt_ref.wav")

        # Generate reference audio if missing (uses Edge-TTS)
        if not Path(prompt_wav).exists():
            logger.info("Generating CosyVoice2 reference audio...")
            try:
                await self._gen_reference_audio(prompt_text, prompt_wav)
            except Exception as e:
                logger.warning(f"Failed to generate reference audio: {e}")
                if self.fallback:
                    logger.warning("Falling back to Edge-TTS")
                    return await self.fallback.synthesize(
                        segments, voice=voice, speed=speed, pitch=pitch,
                    )
                raise CosyVoiceUnavailable(f"Reference audio generation failed: {e}")

        # Build input JSON for batch synthesis
        items = []
        for seg in segments:
            text = seg.translated_text or seg.text
            output_path = str(self.output_dir / f"cosyvoice_{seg.index:04d}.wav")
            items.append({"text": text, "output": output_path, "index": seg.index})

        input_json = json.dumps({
            "model_path": self._model_path,
            "code_path": self._code_path,
            "items": items,
            "prompt_text": prompt_text,
            "prompt_wav": prompt_wav,
            "speed": speed,
        }, ensure_ascii=False)

        script = f"""
import sys, json, torch, torchaudio
sys.path.insert(0, '{self._code_path}')
from cosyvoice.cli.cosyvoice import CosyVoice2

data = json.loads('''{input_json}''')
model = CosyVoice2(data['model_path'], fp16=False)

results = []
for item in data['items']:
    output = None
    for _, result in enumerate(
        model.inference_zero_shot(
            item['text'], data['prompt_text'], data['prompt_wav'], stream=False
        )
    ):
        output = result['tts_speech']
        if data['speed'] != 1.0:
            orig = model.sample_rate
            new = int(orig / data['speed'])
            resampler = torchaudio.transforms.Resample(orig, new)
            output = resampler(output)
    if output is not None:
        torchaudio.save(item['output'], output, model.sample_rate)
        results.append({{'index': item['index'], 'output': item['output']}})

print('COSYVOICE_DONE', json.dumps(results))
"""

        proc = await asyncio.create_subprocess_exec(
            "conda", "run", "-n", self._conda_env, "python", "-c", script,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()

        if proc.returncode != 0 or "COSYVOICE_DONE" not in stdout.decode():
            err = stderr.decode()[:500] if stderr else "unknown"
            logger.error(f"CosyVoice synthesis failed: {err}")
            if self.fallback:
                logger.warning("Falling back to Edge-TTS")
                return await self.fallback.synthesize(
                    segments, voice=voice, speed=speed, pitch=pitch,
                )
            raise CosyVoiceUnavailable(f"Synthesis failed: {err}")

        result_data = json.loads(stdout.decode().strip().split("COSYVOICE_DONE ")[-1])
        output_map = {r["index"]: r["output"] for r in result_data}

        results = []
        for seg in segments:
            if seg.index not in output_map:
                # 漏输出的段跳过：Path("") 即 Path(".")，塞进时间线会毒化整条配音
                logger.error(f"CosyVoice missing output for segment {seg.index}")
                continue
            path = Path(output_map[seg.index])
            dur = self._get_duration(path, seg) if path.exists() else 0.0
            results.append(TTSResult(
                segment_index=seg.index,
                audio_path=path,
                duration=dur,
                adjusted_dur=dur,
                engine="cosyvoice",
            ))

        total_dur = sum(r.duration for r in results)
        logger.info(
            f"CosyVoice synthesis complete: {len(results)} segments, "
            f"total audio: {total_dur:.1f}s"
        )
        return results

    async def _gen_reference_audio(self, text: str, output_path: str) -> None:
        """Generate a short reference wav for CosyVoice2 zero-shot using Edge-TTS.

        必须直 await：asyncio.run 在已运行的事件循环内必抛 RuntimeError，
        会让参考音频永远生成失败并静默回退 Edge-TTS。
        """
        import edge_tts as _edge_tts

        comm = _edge_tts.Communicate(text, voice="zh-CN-YunxiNeural")
        await comm.save(output_path)
        logger.info(f"Reference audio created: {output_path}")

    def _get_duration(self, audio_path: Path, seg: SubtitleSegment) -> float:
        try:
            from video_translator.utils.ffmpeg_utils import extract_audio_duration
            return extract_audio_duration(audio_path)
        except Exception:
            text = seg.translated_text or seg.text
            return len(text) / 4.0
