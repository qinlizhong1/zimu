"""Full pipeline orchestrator: download → extract audio → ASR → optimize → translate → TTS → export."""
import asyncio
import subprocess
import wave
from pathlib import Path
from loguru import logger


async def run_full_pipeline(
    video_path: Path,
    data_dir: Path,
    asr_model: str = "large-v3-turbo",
    translator_name: str = "deepseek",
    tts_engine: str = "cosyvoice",
    tts_voice: str = "default",
    tts_speed: float = 1.0,
    tts_speed_up_limit: float = 1.25,
    tts_code_path: str = "",
    tts_conda_env: str = "cosyvoice",
    tts_instruct: str = "",
    tts_model_path: str = "",
    tts_pronunciation_map: dict | None = None,
    subtitle_mode: str = "burn",
    remove_original_subs: str = "auto",
    ffmpeg_path: str = "/opt/homebrew/bin/ffmpeg",
    deepseek_api_key: str = "",
    deepseek_base_url: str = "https://api.deepseek.com/v1",
    deepseek_max_tokens: int = 4096,
    segment_min: float = 15.0,
    segment_max: float = 35.0,
    source_url: str = "",
    video_title: str = "",
    deepseek_review: bool = True,
    translator_batch_size: int = 20,
    translator_semantic_gap: float | None = 1.5,
) -> Path:
    """Run the complete video translation pipeline.

    Returns path to the final output video.
    """
    task_dir = data_dir / "tasks" / video_path.stem
    task_dir.mkdir(parents=True, exist_ok=True)
    tts_dir = data_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    output_dir = data_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_path = task_dir / "audio.wav"
    final_video = output_dir / f"{video_path.stem}_zh.mp4"

    # ── Step 1: Extract audio ──
    logger.info("Step 1/6: Extracting audio...")
    await _extract_audio(ffmpeg_path, video_path, audio_path)

    # ── Step 2: ASR ──
    logger.info(f"Step 2/6: Transcribing with Faster-Whisper ({asr_model})...")
    from video_translator.core.asr.faster_whisper import FasterWhisperEngine
    asr = FasterWhisperEngine(model_size=asr_model)
    raw_segments = await asr.transcribe(audio_path)
    logger.info(f"  → {len(raw_segments)} raw segments")

    # 净化：超音频时长的幻觉行截断/丢弃 + 相邻重复行折叠（8036 尾段 LONG 根因）
    from video_translator.core.asr.sanitizer import sanitize_segments, wav_duration
    try:
        _audio_dur = wav_duration(audio_path)
    except (wave.Error, OSError) as ex:  # noqa: BLE001 读不到时长则跳过净化
        logger.warning(f"  ! 读取音频时长失败，跳过 ASR 净化: {ex}")
        _audio_dur = 0.0
    raw_segments, _sanitize_stats = sanitize_segments(raw_segments, _audio_dur)
    if any(_sanitize_stats.values()):
        logger.info(f"  → sanitized: {_sanitize_stats}, "
                    f"{len(raw_segments)} segments remain")

    # ── Step 3: Optimize segments ──
    logger.info(f"Step 3/6: Optimizing segments ({segment_min}-{segment_max}s)...")
    from video_translator.core.subtitle.optimizer import SegmentOptimizer
    optimizer = SegmentOptimizer(min_duration=segment_min, max_duration=segment_max)
    result = optimizer.optimize(raw_segments)
    segments = result.segments
    logger.info(f"  → {len(segments)} optimized segments")

    # ── Step 4: Translate ──
    logger.info(f"Step 4/6: Translating with DeepSeek...")
    from video_translator.core.translator.deepseek import (
        DeepSeekTranslator, load_glossary,
    )
    glossary = load_glossary()
    translator = DeepSeekTranslator(
        api_key=deepseek_api_key,
        base_url=deepseek_base_url,
        max_tokens=deepseek_max_tokens,
        review=deepseek_review,
        batch_size=translator_batch_size,
        semantic_gap=translator_semantic_gap,
    )
    segments = await translator.translate_batch(
        segments, glossary=glossary, video_title=video_title)
    translated_count = sum(1 for s in segments if s.translated_text)
    logger.info(f"  → {translated_count}/{len(segments)} segments translated")

    # ── Step 5: TTS ──
    logger.info(f"Step 5/6: Synthesizing speech ({tts_engine})...")
    tts_results = await _run_tts(
        segments, tts_dir, engine=tts_engine, voice=tts_voice, speed=tts_speed,
        code_path=tts_code_path, conda_env=tts_conda_env,
        instruct_text=tts_instruct, model_path=tts_model_path,
        pronunciation_map=tts_pronunciation_map,
        speed_up_limit=tts_speed_up_limit,
    )
    logger.info(f"  → {len(tts_results)} audio files generated")

    # ── Step 6: Compose final video ──
    logger.info("Step 6/6: Composing final video...")
    await _compose_video(
        ffmpeg_path, video_path, segments, tts_results, final_video,
        subtitle_mode=subtitle_mode,
        remove_original_subs=remove_original_subs,
    )

    # ── Export segment metadata as JSON ──
    import json
    meta_path = output_dir / f"{video_path.stem}_zh.json"
    meta = []
    tts_dur_map = {r.segment_index: r.duration for r in tts_results}
    tts_adj_map = {r.segment_index: r.adjusted_dur for r in tts_results}
    for seg in segments:
        meta.append({
            "index": seg.index + 1,
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text,
            "translation": seg.translated_text or "",
            "tts_duration": round(tts_dur_map.get(seg.index, 0), 2),
            "tts_adjusted": round(tts_adj_map.get(seg.index, 0), 2),
            "adj_ratio": round(tts_adj_map.get(seg.index, 0) / (seg.end - seg.start), 3) if seg.end > seg.start else 0,
            "char_count": len(seg.translated_text or ""),
            "confidence": round(seg.confidence, 3),
            "low_confidence": int(bool(seg.confidence) and seg.confidence < 0.4),
        })
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Save original translations snapshot (for --compose-only change detection) ──
    original_path = output_dir / f"{video_path.stem}_original.json"
    original_map = {str(seg.index): seg.translated_text or "" for seg in segments}
    original_path.write_text(json.dumps(original_map, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Export summary text ──
    summary_path = output_dir / "汇总.txt"
    _write_summary(summary_path, source_url, segments, tts_results,
                   quality=_translation_quality(
                       segments, getattr(translator, "stats", None),
                       glossary_n=len(glossary)))

    logger.info(f"Done! Output: {final_video}")
    logger.info(f"Metadata: {meta_path}")
    return final_video


_FLAVOR_WORDS = ("让我们", "然而", "此外", "本质上", "需要注意的是",
                 "换句话说", "总而言之", "综上所述")
_LOW_CONF = 0.4


def _translation_quality(segments, translator_stats: dict | None = None,
                         glossary_n: int = 0) -> dict:
    """翻译质量度量：长度比异常 + AI味词频 + 低置信源段 + 闸门统计。"""
    from video_translator.core.translator.deepseek import nonspace_len

    stats = translator_stats or {}
    anomalies = []
    flavor: dict[str, int] = {}
    low_conf = []
    for seg in segments:
        zh = nonspace_len(seg.translated_text or "")
        en_words = len(seg.text.split())
        if en_words >= 5 and (zh / en_words > 2.5 or zh / en_words < 0.4):
            anomalies.append(seg.index)
        tr = seg.translated_text or ""
        for w in _FLAVOR_WORDS:
            c = tr.count(w)
            if c:
                flavor[w] = flavor.get(w, 0) + c
        if seg.confidence and seg.confidence < _LOW_CONF:
            low_conf.append(seg.index)
    return {
        "glossary_terms": glossary_n,
        "review_changed": stats.get("review_changed", 0),
        "review_attempted": stats.get("review_attempted", False),
        "review_error": stats.get("review_error", ""),
        "ratio_anomalies": anomalies,
        "flavor": flavor,
        "low_confidence": low_conf,
        "glossary_fixed": stats.get("glossary_fixed", 0),
        "glossary_violations": stats.get("glossary_violations", []),
        "number_flags": stats.get("number_flags", []),
        "tm_reused": stats.get("tm_reused", 0),
    }


def _write_summary(path: Path, source_url: str, segments, tts_results=None,
                   quality: dict | None = None) -> None:
    """Write summary file with URL, timing table, Chinese text, and English text."""
    parts = []
    # Section 1: Video source — clean shell escape characters
    parts.append(source_url.replace("\\", "") if source_url else "(local file)")
    parts.append("")

    # Section 2: Timing table
    dur_map = {}
    if tts_results:
        dur_map = {r.segment_index: r.duration for r in tts_results}
    adj_map = {}
    if tts_results:
        adj_map = {r.segment_index: r.adjusted_dur for r in tts_results}
    header = f"{'Idx':>4s}  {'Slot(s)':>8s}  {'TTS(s)':>8s}  {'Ratio':>6s}      {'AdjTTS':>8s}  {'AdjRatio':>8s}  Status      Flag"
    parts.append(header)
    parts.append("-" * len(header))
    for seg in segments:
        slot = seg.end - seg.start
        tts = dur_map.get(seg.index, 0.0)
        adj = adj_map.get(seg.index, tts)
        ratio = tts / slot if slot > 0 else 0.0
        adj_ratio = adj / slot if slot > 0 else 0.0
        adiff = adj - tts
        if abs(adiff) > 0.1:
            status = f"SLOW ({adiff:+.0f}s)" if adiff > 0 else f"FAST ({adiff:+.0f}s)"
        elif ratio > 1.0:
            status = "LONG"
        else:
            status = "OK"
        flag = "x" if adj_ratio > 1.0 else ""
        parts.append(
            f"{seg.index+1:4d}  {slot:8.2f}  {tts:8.2f}  {ratio:6.2f}      {adj:8.2f}  {adj_ratio:8.2f}  {status:<10s}  {flag}"
        )
    parts.append("")

    if quality:
        def _ids(xs):
            xs = xs or []
            if not xs:
                return "（无）"
            shown = ",".join(str(i) for i in xs[:20])
            return f"（段 {shown}{'…' if len(xs) > 20 else ''}）"

        if quality.get("review_error"):
            review_txt = f"审校失败（保留原译: {quality['review_error']}）"
        elif quality.get("review_attempted"):
            review_txt = f"审校修订 {quality.get('review_changed', 0)} 段"
        else:
            review_txt = "审校未开"
        flavor = quality.get("flavor") or {}
        flavor_n = sum(flavor.values())
        flavor_txt = ""
        if flavor_n:
            top = sorted(flavor.items(), key=lambda kv: -kv[1])[:3]
            flavor_txt = "（" + "，".join(f"{w}{n}" for w, n in top) + "）"
        parts.append(
            f"翻译质量: 术语表 {quality.get('glossary_terms', 0)} 条 | "
            f"术语修正 {quality.get('glossary_fixed', 0)} | "
            f"{review_txt} | "
            f"翻译记忆 {quality.get('tm_reused', 0)} | "
            f"语域残留 {flavor_n} 处{flavor_txt} | "
            f"低置信源段 {len(quality.get('low_confidence', []))} 段"
            f"{_ids(quality.get('low_confidence'))} | "
            f"术语违例 {len(quality.get('glossary_violations', []))} 段"
            f"{_ids([i for i, _ in quality.get('glossary_violations', [])])} | "
            f"数字疑点 {len(quality.get('number_flags', []))} 段"
            f"{_ids([i for i, _ in quality.get('number_flags', [])])} | "
            f"长度比异常 {len(quality.get('ratio_anomalies', []))} 段"
            f"{_ids(quality.get('ratio_anomalies'))}"
        )
        parts.append("")

    # Section 3: All Chinese translations
    zh_lines = [seg.translated_text or "" for seg in segments]
    parts.append("".join(zh_lines))
    parts.append("")

    # Section 4: All English originals
    en_lines = [seg.text for seg in segments]
    parts.append(" ".join(en_lines))
    path.write_text("\n".join(parts), encoding="utf-8")


async def _extract_audio(ffmpeg: str, video: Path, output: Path) -> None:
    cmd = [
        ffmpeg, "-i", str(video),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        "-y", str(output),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed: {stderr.decode()}")


async def _run_tts(
    segments, tts_dir: Path, engine: str, voice: str, speed: float,
    code_path: str = "", conda_env: str = "cosyvoice",
    instruct_text: str = "", model_path: str = "",
    pronunciation_map: dict | None = None,
    speed_up_limit: float = 1.25,
):
    from video_translator.core.tts.edge_tts import EdgeTTSEngine
    from video_translator.core.tts.cosyvoice import CosyVoiceEngine
    from video_translator.core.tts.base import TTSEngine

    edge = EdgeTTSEngine(voice=voice, data_dir=tts_dir.parent, pronunciation_map=pronunciation_map, speed_up_limit=speed_up_limit)

    tts: TTSEngine
    if engine == "edge-tts":
        tts = edge
    elif engine == "chat-tts":
        from video_translator.core.tts.chat_tts import ChatTTSEngine
        tts = ChatTTSEngine(data_dir=tts_dir.parent)
    else:
        from video_translator.core.tts.cosyvoice import CosyVoiceEngine
        tts = CosyVoiceEngine(
            model_path=model_path, data_dir=tts_dir.parent, fallback_engine=edge,
            code_path=code_path, conda_env=conda_env,
            instruct_text=instruct_text,
        )

    return await tts.synthesize(segments, voice=voice, speed=speed)


async def _compose_video(
    ffmpeg: str, video: Path, segments, tts_results, output: Path,
    subtitle_mode: str = "burn",
    remove_original_subs: str = "auto",
) -> None:
    """Compose final video with optional subtitle embedding."""
    tts_list = sorted(tts_results, key=lambda r: r.segment_index)

    # Build TTS timeline audio if we have TTS results
    tts_audio: Path | None = None
    if tts_list:
        tts_audio = await _build_tts_timeline(ffmpeg, segments, tts_list, output)

    if subtitle_mode == "none":
        # No Chinese subtitles — optionally wipe original hard subs, replace audio
        vf = await _build_removal_filter(ffmpeg, video, segments, output, remove_original_subs)
        await _replace_audio_only(ffmpeg, video, tts_audio, output, video_filters=vf)
        return

    # Write SRT for subtitle modes
    srt_path = output.with_suffix(".srt")
    from video_translator.core.subtitle.parser import export_srt
    export_srt(segments, srt_path)

    if subtitle_mode == "soft":
        logger.info("  Soft subtitles (muxed into container)")
        await _soft_sub(ffmpeg, video, srt_path, tts_audio, output)
        return

    # Default: burn hard subtitles
    has_libass = _check_libass(ffmpeg)
    if has_libass:
        logger.info("  Hard subtitles (burned via libass)")
        await _hard_sub(ffmpeg, video, srt_path, tts_audio, output)
    else:
        logger.info("  Hard subtitles (burned via PIL overlay)")
        from video_translator.services.subtitle_burner import burn_subtitles_pil
        await burn_subtitles_pil(ffmpeg, video, segments, tts_audio, output)


def _check_libass(ffmpeg: str) -> bool:
    """Check if FFmpeg was compiled with libass support."""
    import subprocess as sp
    try:
        r = sp.run([ffmpeg, "-filters"], capture_output=True, text=True, timeout=5)
        return "subtitles" in r.stdout
    except Exception:
        return False


def _replace_audio_cmd(
    ffmpeg: str, video: Path, tts_audio: Path | None, output: Path,
    video_filters: str = "",
) -> list[str]:
    """Build command replacing video audio with TTS audio, no subtitles."""
    cmd = [ffmpeg]
    if tts_audio is not None:
        cmd += ["-i", str(video), "-i", str(tts_audio)]
    else:
        cmd += ["-i", str(video)]
    if video_filters:
        cmd += ["-vf", video_filters]
    if tts_audio is not None:
        cmd += ["-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
        "-b:v", "2M", "-y", str(output),
    ]
    return cmd


async def _replace_audio_only(
    ffmpeg: str, video: Path, tts_audio: Path | None, output: Path,
    video_filters: str = "",
) -> None:
    """Replace video audio with TTS audio, no subtitles."""
    if tts_audio is not None and not tts_audio.exists():
        tts_audio = None
    cmd = _replace_audio_cmd(ffmpeg, video, tts_audio, output, video_filters)
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio-only failed: {stderr.decode()[-500:]}")


def _default_band_bbox(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Fallback subtitle band: centered 80% width, near frame bottom."""
    w = int(frame_w * 0.8)
    h = int(frame_h * 0.1)
    return (frame_w - w) // 2, frame_h - int(frame_h * 0.12), w, h


async def _build_removal_filter(
    ffmpeg: str, video: Path, segments, output: Path, mode: str,
) -> str:
    """Build delogo filter removing original subs; empty string = keep as-is."""
    from video_translator.services.subtitle_detector import (
        build_delogo_filter, detect_hard_subtitles, merge_time_windows, probe_size,
    )

    if mode == "off" or not segments:
        return ""

    if mode == "always":
        w, h = await probe_size(ffmpeg, video)
        if w is None:
            return ""
        bbox = _default_band_bbox(w, h)
    else:  # auto
        cache = output.parent / f"{video.stem}_subdetect.json"
        result = await detect_hard_subtitles(ffmpeg, video, segments, cache_path=cache)
        if not result.has_subtitles or result.bbox is None:
            return ""
        w, h = await probe_size(ffmpeg, video)
        bbox = result.bbox

    windows = merge_time_windows(segments)
    if not windows or w is None:
        return ""
    return build_delogo_filter(bbox, windows, frame_w=w, frame_h=h)


def _build_timeline_cmd(
    ffmpeg: str, segments, tts_results, output: Path,
) -> list[str] | None:
    """Build ffmpeg command placing TTS segments onto a full-length silence base."""
    seg_map = {s.index: s for s in segments}

    inputs = []
    filter_lines = []
    # 静音基底 [0:a] 参与混音：时间线垫满总时长，防 -shortest 截掉片尾
    audio_mix_inputs = ["[0:a]"]

    n = 0
    for tts in tts_results:
        seg = seg_map.get(tts.segment_index)
        if seg is None:
            continue
        n += 1
        inputs.extend(["-i", str(tts.audio_path)])
        delay_ms = int(seg.start * 1000)
        filter_lines.append(f"[{n}:a]adelay={delay_ms}|{delay_ms}[a{n-1}]")
        audio_mix_inputs.append(f"[a{n-1}]")

    if n == 0:
        return None

    amix_filter = f"{' '.join(audio_mix_inputs)}amix=inputs={len(audio_mix_inputs)}:duration=longest:normalize=0[aout]"
    filter_complex = ";".join(filter_lines + [amix_filter])

    # Use finite duration for silence base to prevent infinite encode
    total_dur = max((s.end for s in segments), default=60)
    return [
        ffmpeg,
        "-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono:d={total_dur + 60}",
    ] + inputs + [
        "-filter_complex", filter_complex,
        "-map", "[aout]",
        "-ac", "1", "-ar", "16000",
        "-y", str(output),
    ]


async def _build_tts_timeline(
    ffmpeg: str, segments, tts_results, output: Path,
) -> Path | None:
    """Create a single audio file with TTS segments placed at correct timestamps."""
    timeline_path = output.with_suffix(".tts_timeline.wav")
    cmd = _build_timeline_cmd(ffmpeg, segments, tts_results, timeline_path)
    if cmd is None:
        return None

    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        logger.warning(f"TTS timeline build failed, continuing without TTS audio: {stderr.decode()[-200:]}")
        return None

    return timeline_path


async def _hard_sub(
    ffmpeg: str, video: Path, srt_path: Path,
    tts_audio: Path | None, output: Path,
) -> None:
    """Burn subtitles into video using libass with proper styling."""
    # Generate styled ASS subtitle file
    ass_path = srt_path.with_suffix(".ass")
    _srt_to_ass(srt_path, ass_path)

    # Use ass filter with native libass rendering — handles font size/positioning correctly
    vf = f"ass={str(ass_path)}"

    if tts_audio and tts_audio.exists():
        cmd = [
            ffmpeg, "-i", str(video), "-i", str(tts_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            "-b:v", "2M",
            "-shortest", "-y", str(output),
        ]
    else:
        cmd = [
            ffmpeg, "-i", str(video),
            "-vf", vf,
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            "-b:v", "2M",
            "-y", str(output),
        ]

    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg hard-sub failed: {stderr.decode()[-500:]}")


def _char_width(ch: str) -> float:
    """Return visual width unit for a character. CJK=1.0, ASCII=0.5."""
    if '一' <= ch <= '鿿' or '　' <= ch <= '〿' or '＀' <= ch <= '￯':
        return 1.0
    return 0.5


def _wrap_chinese_line(text: str, max_units: int = 40) -> list[str]:
    """Strict greedy fill by visual width units. CJK=1, ASCII=0.5."""
    total = sum(_char_width(ch) for ch in text)
    if total <= max_units:
        return [text]

    lines = []
    remaining = text
    while remaining:
        acc = 0.0
        cut = 0
        for i, ch in enumerate(remaining):
            w = _char_width(ch)
            if acc + w > max_units and cut > 0:
                cut = i
                break
            acc += w
            cut = i + 1
        lines.append(remaining[:cut])
        remaining = remaining[cut:]
    return lines


def _srt_to_ass(srt_path: Path, ass_path: Path) -> None:
    """Convert SRT to ASS with embedded Chinese-friendly styling."""
    import re

    srt_text = srt_path.read_text(encoding="utf-8")
    blocks = srt_text.strip().split("\n\n")

    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Heiti SC,44,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,2,2,60,60,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = ""
    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 3:
            continue
        # Line 0: index, Line 1: time range, Line 2+: text
        times = lines[1].split(" --> ")
        start = _srt_time_to_ass(times[0].strip())
        end = _srt_time_to_ass(times[1].strip())
        full_text = "".join(lines[2:])
        wrapped = _wrap_chinese_line(full_text)
        if len(wrapped) > 1:
            wrapped[-1] = "{\\an1}" + wrapped[-1]
        text = "\\N".join(wrapped)

        events += f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n"

    ass_path.write_text(ass_header + events, encoding="utf-8")


def _srt_time_to_ass(srt_time: str) -> str:
    """Convert SRT timestamp (00:00:00,000) to ASS timestamp (0:00:00.00)."""
    # SRT: HH:MM:SS,mmm → ASS: H:MM:SS.cc
    parts = srt_time.replace(",", ":").split(":")
    h, m, s, ms = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    total_sec = h * 3600 + m * 60 + s + ms / 1000
    h2 = int(total_sec // 3600)
    m2 = int((total_sec % 3600) // 60)
    s2 = int(total_sec % 60)
    cs = int((total_sec % 1) * 100)
    return f"{h2}:{m2:02d}:{s2:02d}.{cs:02d}"


async def _soft_sub(
    ffmpeg: str, video: Path, srt_path: Path,
    tts_audio: Path | None, output: Path,
) -> None:
    """Mux SRT as soft subtitle track + optionally mix TTS audio."""
    output_mp4 = output.with_suffix(".mp4")

    if tts_audio and tts_audio.exists():
        # Replace original audio with TTS Chinese audio + soft subtitles
        cmd = [
            ffmpeg,
            "-i", str(video),
            "-i", str(tts_audio),
            "-i", str(srt_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-map", "2:s:0",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac",
            "-c:s", "mov_text",
            "-shortest",
            "-y", str(output_mp4),
        ]
    else:
        cmd = [
            ffmpeg,
            "-i", str(video),
            "-i", str(srt_path),
            "-map", "0:v:0",
            "-map", "0:a:0",
            "-map", "1:s:0",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-c:a", "aac",
            "-c:s", "mov_text",
            "-y", str(output_mp4),
        ]

    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg soft-sub failed: {stderr.decode()[-500:]}")

    # Ensure output path matches expected
    if output_mp4 != output:
        output_mp4.rename(output)
