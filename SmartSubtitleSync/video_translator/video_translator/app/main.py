"""Entry point for video_translator — CLI and GUI modes."""
import sys
import asyncio
import argparse
from pathlib import Path

from loguru import logger
from video_translator.config.settings import AppSettings
from video_translator.utils.logger import setup_logger
from video_translator.app.container import PluginRegistry


def main_gui() -> None:
    import qasync
    from PySide6.QtWidgets import QApplication
    from video_translator.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Video Translator")

    loop = qasync.QEventLoop(app)
    sys._asyncio_loop = loop  # make asyncio.get_event_loop() work

    window = MainWindow()
    window.set_stages([
        "download", "transcribe", "optimize",
        "translate", "synthesize", "compose", "export",
    ])
    window.show()

    with loop:
        loop.run_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Video Translator")
    parser.add_argument("video", nargs="?", help="Path to video file or URL")
    parser.add_argument("--config", help="Path to config YAML")
    parser.add_argument("--output", "-o", default=None, help="Output directory (default: ./video_translator_data)")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--tts-engine", choices=["cosyvoice", "edge-tts", "chat-tts"], help="TTS engine (default: from config)")
    parser.add_argument("--tts-speed-up-limit", type=float, default=1.25, help="Speed-up ratio upper limit (default: 1.25)")
    parser.add_argument("--subtitle-mode", choices=["burn", "soft", "none"], help="Subtitle mode: burn (default), soft, or none")
    parser.add_argument("--remove-original-subs", choices=["auto", "off", "always"], help="Remove original hard subtitles in none mode: auto (detect, default), off, or always")
    parser.add_argument("--segment-min", type=float, default=None, help="Min segment duration in seconds (default: 15)")
    parser.add_argument("--segment-max", type=float, default=None, help="Max segment duration in seconds (default: 35)")
    parser.add_argument("--compose-only", action="store_true", help="Skip to compose: merge existing SRT+audio into video")
    parser.add_argument("--no-review", action="store_true", help="关闭两遍审校（engines.deepseek.review 默认开）")
    parser.add_argument("--srt", help="SRT subtitle file (for --compose-only)")
    parser.add_argument("--ui", action="store_true", help="Launch GUI (default)")
    return parser


def main_cli(args: argparse.Namespace) -> None:
    setup_logger(level=args.log_level)
    settings = AppSettings.from_yaml(args.config)

    if args.segment_min is not None:
        settings.segment.min_duration = args.segment_min
    if args.segment_max is not None:
        settings.segment.max_duration = args.segment_max

    # Override data_dir from CLI --output if specified
    data_dir = Path(args.output) if args.output else Path(settings.data_dir).resolve()

    print(f"Video Translator v0.1.0")
    print(f"ASR: {settings.asr.model} | Translator: DeepSeek | TTS: {args.tts_engine or settings.tts.engine}")
    print(f"Segment: {settings.segment.min_duration}-{settings.segment.max_duration}s")
    print(f"Data dir: {data_dir}")

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "tasks").mkdir(exist_ok=True)
    (data_dir / "tts").mkdir(exist_ok=True)
    (data_dir / "output").mkdir(exist_ok=True)

    registry = PluginRegistry()
    print(f"Plugin registry initialized. Registered types: {len(registry._plugins)}")

    if args.compose_only:
        if not args.video:
            print("Error: --compose-only requires a video file")
            print("Usage: python -m video_translator.app.main --compose-only input.mp4 [--srt subtitles.srt]")
            return
        video_path = Path(args.video)
        if not video_path.exists():
            print(f"Error: video file not found: {args.video}")
            return
        asyncio.run(_run_compose_only(video_path, args, settings, data_dir))
    elif args.video:
        video_path = Path(args.video)
        if video_path.exists():
            print(f"Processing local file: {video_path}")
            asyncio.run(_run_pipeline(video_path, settings, data_dir, source_url=str(video_path), tts_engine=args.tts_engine, subtitle_mode=args.subtitle_mode, tts_speed_up_limit=args.tts_speed_up_limit, remove_original_subs=args.remove_original_subs, video_title=video_path.stem, no_review=args.no_review))
        else:
            print(f"Downloading: {args.video}")
            asyncio.run(_download_and_process(args.video, settings, data_dir, tts_engine=args.tts_engine, sub_mode=args.subtitle_mode, tts_speed_up_limit=args.tts_speed_up_limit, remove_original_subs=args.remove_original_subs, no_review=args.no_review))
    else:
        print("No input specified. Foundation modules loaded successfully.")


async def _download_and_process(url: str, settings, data_dir: Path, tts_engine: str | None = None, sub_mode: str = "burn", tts_speed_up_limit: float = 1.25, remove_original_subs: str | None = None, no_review: bool = False) -> None:
    from video_translator.services.download_service import download_video, detect_platform

    platform = detect_platform(url)
    if platform is None:
        print(f"Error: Unsupported URL. Supported platforms: youtube, bilibili, twitter(x), tiktok")
        return

    download_dir = data_dir / "downloads"
    print(f"Platform: {platform}")
    print(f"Downloading to: {download_dir}")

    try:
        result = await download_video(url, output_dir=download_dir)
        print(f"  ✓ Downloaded: {result['title']} ({result['duration']:.0f}s)")
        print(f"  File: {result['path']}")

        # Run the full pipeline
        await _run_pipeline(result["path"], settings, data_dir, source_url=url, tts_engine=tts_engine, subtitle_mode=sub_mode, tts_speed_up_limit=tts_speed_up_limit, remove_original_subs=remove_original_subs, video_title=str(result.get("title") or ""), no_review=no_review)
    except Exception as e:
        print(f"\nDownload failed: {e}")


async def _run_pipeline(video_path, settings, data_dir: Path, source_url: str = "", tts_engine: str | None = None, subtitle_mode: str = "burn", tts_speed_up_limit: float = 1.25, remove_original_subs: str | None = None, video_title: str = "", no_review: bool = False) -> None:
    from video_translator.services.pipeline_runner import run_full_pipeline

    print(f"\n{'='*50}")
    print(f"Starting full translation pipeline")
    print(f"{'='*50}")

    try:
        output = await run_full_pipeline(
            video_path=Path(video_path),
            data_dir=data_dir,
            source_url=source_url,
            asr_model=settings.asr.model,
            segment_min=settings.segment.min_duration,
            segment_max=settings.segment.max_duration,
            ffmpeg_path=settings.export.ffmpeg_path,
            deepseek_api_key=settings.engines.deepseek.api_key,
            deepseek_base_url=settings.engines.deepseek.base_url,
            deepseek_max_tokens=settings.engines.deepseek.max_tokens,
            tts_engine=tts_engine or settings.tts.engine,
            tts_voice=settings.engines.edge_tts.voice,
            tts_code_path=settings.engines.cosyvoice.code_path,
            tts_conda_env=settings.engines.cosyvoice.conda_env,
            tts_instruct=settings.engines.cosyvoice.instruct_text,
            tts_model_path=settings.engines.cosyvoice.model_path,
            tts_pronunciation_map=settings.tts.pronunciation_map,
            subtitle_mode=subtitle_mode or settings.subtitle.mode,
            remove_original_subs=remove_original_subs or settings.subtitle.remove_original_subs,
            tts_speed_up_limit=tts_speed_up_limit,
            video_title=video_title,
            # 组合逻辑：v2 yaml（engines.deepseek.review）为基线，--no-review 旗标可压过
            deepseek_review=bool(settings.engines.deepseek.review) and not no_review,
            translator_batch_size=settings.engines.deepseek.batch_size,
            translator_semantic_gap=settings.engines.deepseek.semantic_gap,
        )
        print(f"\n{'='*50}")
        print(f"  ✓ Pipeline complete!")
        print(f"  Output: {output}")
        print(f"{'='*50}")
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        print(f"\nPipeline error: {e}")


async def _run_compose_only(video_path: Path, args, settings, data_dir: Path) -> None:
    """Re-compose video from existing JSON/SRT and TTS audio without re-running pipeline."""
    import json
    from video_translator.services.pipeline_runner import _compose_video
    from video_translator.models.segment import SubtitleSegment
    from video_translator.core.subtitle.parser import parse_srt

    # Prefer JSON (has translations), fall back to SRT
    json_path = None
    srt_path = None
    segments = None

    if args.srt:
        p = Path(args.srt)
        if p.suffix == ".json":
            json_path = p
        else:
            srt_path = p
    else:
        default_json = data_dir / "output" / "input_zh.json"
        default_srt = data_dir / "output" / "input_zh.srt"
        if default_json.exists():
            json_path = default_json
        elif default_srt.exists():
            srt_path = default_srt

    if json_path and json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as ex:
            # 常见成因：手工编辑译文时引入未转义的英文双引号（1390）
            print(f"Error: {json_path} 不是合法 JSON（第 {ex.lineno} 行第 {ex.colno} 列: {ex.msg}）")
            hint = ""
            try:
                _line = json_path.read_text(encoding="utf-8").splitlines()[ex.lineno - 1]
                hint = _line[max(0, ex.colno - 20):ex.colno + 20]
            except Exception:  # noqa: BLE001
                pass
            print(f"  出错内容片段: …{hint}…")
            print("  提示: 译文中的英文双引号 \" 必须转义为 \\\" 或改用中文引号 “ ”")
            return
        segments = []
        for item in data:
            segments.append(SubtitleSegment(
                index=item["index"] - 1,
                start=item["start"],
                end=item["end"],
                text=item.get("text", ""),
                translated_text=item.get("translation", ""),
            ))
        print(f"Loaded {len(segments)} segments from {json_path}")
        # Also find the SRT for comparison (detect changed translations)
        if not srt_path:
            srt_path = data_dir / "output" / "input_zh.srt"
    elif srt_path and srt_path.exists():
        segments = parse_srt(srt_path)
        print(f"Loaded {len(segments)} segments from {srt_path}")
    else:
        print("Error: No subtitle file found. Use --srt to specify JSON or SRT.")
        print(f"  Looked in: {data_dir / 'output'}")
        return

    # Find existing TTS audio files
    tts_dir = data_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    import re
    existing_tts = {}
    for f in sorted(tts_dir.glob("edge_tts_*.mp3")) if tts_dir.exists() else []:
        m = re.match(r"^edge_tts_(\d+)(?:_adj)?$", f.stem)
        if m:
            # sorted 后 base 先于 _adj、_adj 覆盖 → 复用时优先变速版
            existing_tts[int(m.group(1))] = f

    # Load ORIGINAL translations from snapshot (created once, never overwritten by --compose-only)
    original_path = data_dir / "output" / "input_original.json"
    old_translation = {}
    if original_path.exists():
        old_translation = json.loads(original_path.read_text(encoding="utf-8"))
    else:
        # No snapshot yet — force re-synthesize all segments, then save snapshot
        print("  No _original.json found — will synthesize all segments and create snapshot")

    # Detect which segments have changed translations
    from video_translator.models.audio import TTSResult
    tts_results = []
    changed_segments = []
    for seg in segments:
        new_text = seg.translated_text or ""
        old_text = old_translation.get(str(seg.index), "")
        if old_text and seg.index in existing_tts and new_text == old_text:
            # Translation unchanged — reuse existing TTS audio
            tts_results.append(TTSResult(
                segment_index=seg.index,
                audio_path=existing_tts[seg.index],
                duration=0.0,
                engine="edge-tts",
            ))
        elif new_text:
            # Translation changed or new — need to synthesize
            changed_segments.append(seg)
            for old in tts_dir.glob(f"edge_tts_{seg.index:04d}*.mp3"):
                old.unlink(missing_ok=True)

    if changed_segments:
        print("Step 1/3: Synthesizing TTS "
              f"({len(changed_segments)}/{len(segments)} changed)...")
        new_results = await _synthesize_changed(tts_dir, changed_segments, settings, speed_up_limit=args.tts_speed_up_limit)
        for r in new_results:
            old = [i for i, t in enumerate(tts_results) if t.segment_index == r.segment_index]
            if old:
                tts_results[old[0]] = r
            else:
                tts_results.append(r)
        tts_results.sort(key=lambda r: r.segment_index)
        print(f"  TTS updated: {len(changed_segments)} segments re-synthesized")
    else:
        print("Step 1/3: Synthesizing TTS (no changes)")

    # Save current translations as the new reference snapshot
    new_original = {str(seg.index): seg.translated_text or "" for seg in segments}
    original_path.write_text(json.dumps(new_original, ensure_ascii=False, indent=2), encoding="utf-8")

    # Probe all TTS files for actual durations and update JSON
    if json_path and json_path.exists():
        from video_translator.utils.ffmpeg_utils import extract_audio_duration
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for r in tts_results:
            try:
                dur = round(extract_audio_duration(r.audio_path), 2)
                r.adjusted_dur = dur
                if r.duration == 0.0:
                    # 复用段：base 时长已不可考，两列同记实际文件时长，避免假 SLOW/归零 Ratio
                    r.duration = dur
                for item in data:
                    if item["index"] - 1 == r.segment_index:
                        item["tts_duration"] = r.duration
                        item["tts_adjusted"] = dur
            except Exception:
                pass
        json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  JSON updated with new TTS durations")

    if tts_results:
        print(f"Total TTS audio: {len(tts_results)} segments")
    else:
        print("No TTS audio — composing without Chinese dubbing")

    output_path = data_dir / "output" / f"{video_path.stem}_zh.mp4"

    print("Step 2/3: Composing final video...")
    print(f"  Video: {video_path}")
    print(f"  SRT:   {srt_path}")
    print(f"  TTS:   {len(tts_results)} segments")
    print(f"  Output:{output_path}")

    await _compose_video(
        ffmpeg=settings.export.ffmpeg_path,
        video=video_path,
        segments=segments,
        tts_results=tts_results,
        output=output_path,
        subtitle_mode=args.subtitle_mode or settings.subtitle.mode,
        remove_original_subs=getattr(args, "remove_original_subs", None) or settings.subtitle.remove_original_subs,
    )

    # Regenerate summary — preserve original URL from existing file
    from video_translator.services.pipeline_runner import _write_summary
    summary_path = data_dir / "output" / "汇总.txt"
    source = _read_source_url(summary_path) or str(video_path)
    _write_summary(summary_path, source, segments, tts_results)

    print(f"\n  ✓ Composition complete!")
    print(f"  Output: {output_path}")


def _read_source_url(path: Path) -> str | None:
    """Read the original URL from the first line of an existing summary file."""
    if path.exists():
        first = path.read_text(encoding="utf-8").split("\n")[0].strip()
        if first and not first.startswith("/") and not first.startswith("./"):
            return first
    return None


async def _synthesize_changed(tts_dir: Path, segments, settings, speed_up_limit: float = 1.25):
    """Synthesize TTS only for the given segments."""
    from video_translator.core.tts.edge_tts import EdgeTTSEngine

    voice = settings.engines.edge_tts.voice
    engine = EdgeTTSEngine(
        voice=voice, data_dir=tts_dir.parent,
        pronunciation_map=settings.tts.pronunciation_map,
        speed_up_limit=speed_up_limit,
    )
    return await engine.synthesize(segments, voice=voice)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Default to GUI if no arguments and no video specified, or explicit --ui
    if args.ui or (not args.video and len(sys.argv) == 1):
        main_gui()
    else:
        main_cli(args)


if __name__ == "__main__":
    main()
