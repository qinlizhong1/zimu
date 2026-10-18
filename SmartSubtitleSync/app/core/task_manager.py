"""任务流水线：阶段状态机、任务目录、中断恢复、并发锁（spec §12）。

阶段顺序：probe→extract→align→segment→srt→burn→verify。每阶段完成即
落盘 state.json（阶段、输入/配置哈希、产物清单）；恢复仅当 video/script/
config 三哈希匹配，否则全重跑。取消/异常清理临时物（音频、memmap），
保留 SRT/报告/日志。同输出视频以 flock 互斥，并发立即报 OutputLocked。
"""
import fcntl
import hashlib
import json
import pickle
import threading
import uuid
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path

from app.core.errors import OperationCancelled
from app.core.report_writer import write_report
from app.core.script_normalizer import load_script
from app.models.task import Stage, TaskResult
from app.utils.config import AppConfig

STAGE_ORDER = ["probe", "extract", "align", "segment", "srt", "burn", "verify"]

# 每阶段写入 ctx 的产物键（fake 注入须遵守同一契约）
_STAGE_KEYS = {
    "probe": ["video_info"],
    "extract": ["wav"],
    "align": ["alignment"],
    "segment": ["cues", "seg_issues"],
    "srt": ["srt_path"],
    "burn": ["out_video"],
    "verify": ["verify_issues"],
}


class OutputLocked(Exception):
    """同输出目标已被其他任务占用。"""


@dataclass
class TaskInputs:
    video: Path
    script: Path
    output_dir: Path
    cfg: AppConfig


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def _config_fingerprint(cfg: AppConfig) -> str:
    def _plain(o):
        if is_dataclass(o):
            return {k: _plain(v) for k, v in asdict(o).items()}
        return o
    blob = json.dumps(_plain(cfg), sort_keys=True, ensure_ascii=False,
                      default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _default_impls() -> dict:
    def probe(ctx, cancel=None, progress=None):
        from app.core.media_probe import probe as _probe
        ctx["video_info"] = _probe(ctx["video"])

    def extract(ctx, cancel=None, progress=None):
        from app.core.audio_extractor import extract_wav
        wav = ctx["task_dir"] / "audio.wav"
        ctx["wav"] = extract_wav(ctx["video"], wav)

    def align(ctx, cancel=None, progress=None):
        from app.core.aligner_service import run_alignment
        ctx["alignment"] = run_alignment(ctx["wav"], ctx["script_text"],
                                         ctx["cfg"], cancel, progress=progress)

    def segment(ctx, cancel=None, progress=None):
        from app.core.romanizer import build_chain
        from app.core.subtitle_segmenter import SegmentConfig, segment
        cfg = ctx["cfg"]
        norm, _ = build_chain(ctx["script_text"])
        seg_cfg = SegmentConfig(
            max_chars_per_line=cfg.segment.get("max_chars_per_line", 18),
            max_lines=cfg.segment.get("max_lines", 2),
            min_duration=cfg.segment.get("min_duration", 0.8),
            max_duration=cfg.segment.get("max_duration", 6.0),
            pause_break=cfg.segment.get("pause_break", 0.4))
        audio_dur = ctx["video_info"].container_duration
        ctx["cues"], ctx["seg_issues"] = segment(
            ctx["alignment"].spans, norm, audio_dur, seg_cfg)

    def srt(ctx, cancel=None, progress=None):
        from app.core.subtitle_writer import write_srt
        p = ctx["output_dir"] / f"{ctx['stem']}.srt"
        ctx["srt_path"] = p
        ctx["srt_issues"] = write_srt(ctx["cues"], p,
                                      ctx["video_info"].container_duration)

    def burn(ctx, cancel=None, progress=None):
        from app.core.video_renderer import BurnStyle, burn as _burn
        b = ctx["cfg"].burn
        style = BurnStyle(
            font=b.get("font", "Hiragino Sans GB"),
            font_width_ratio=b.get("font_size_ratio", 0.05),
            primary_color=b.get("primary_color", "&H00FFFFFF"),
            outline_color=b.get("outline_color", "&H00000000"),
            outline_width=b.get("outline_width", 2),
            margin_v=b.get("margin_v", 40))
        out = ctx["output_dir"] / f"{ctx['stem']}_subtitled.mp4"
        ctx["out_video"] = _burn(ctx["video"], ctx["srt_path"], out, style,
                                 crf=b.get("crf", 20), progress=progress,
                                 cancel=cancel)

    def verify(ctx, cancel=None, progress=None):
        from app.core.video_renderer import verify_output
        ctx["verify_issues"] = verify_output(ctx["out_video"],
                                             ctx["video_info"])

    return {"probe": probe, "extract": extract, "align": align,
            "segment": segment, "srt": srt, "burn": burn, "verify": verify}


class TaskManager:
    def __init__(self, inputs: TaskInputs,
                 stage_impls: dict | None = None):
        self.inputs = inputs
        self.impls = stage_impls or _default_impls()
        self.tasks_root = Path(inputs.output_dir) / ".tasks"
        self.tasks_root.mkdir(parents=True, exist_ok=True)
        self._lock_fh = None

    # ---- 哈希与恢复 ----
    def _fingerprints(self) -> dict:
        return {"video": _sha256_file(self.inputs.video),
                "script": _sha256_file(self.inputs.script),
                "config": _config_fingerprint(self.inputs.cfg)}

    def _find_resumable(self) -> Path | None:
        fp = self._fingerprints()
        for d in sorted(self.tasks_root.iterdir()):
            state_file = d / "state.json"
            if not state_file.exists():
                continue
            try:
                state = json.loads(state_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if state.get("input_sha256") == fp and state.get("artifacts"):
                return d
        return None

    def _write_state(self, task_dir: Path, state: dict) -> None:
        tmp = task_dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(task_dir / "state.json")

    def _persist_artifacts(self, task_dir: Path, stage: str, ctx: dict) -> dict:
        """阶段产物落盘：文件类记路径，内存类 pickle，供恢复复用。"""
        arts = {}
        for key in _STAGE_KEYS[stage]:
            val = ctx.get(key)
            if val is None:
                continue
            if isinstance(val, Path):
                arts[key] = str(val)
            else:
                p = task_dir / f"{key}.pkl"
                p.write_bytes(pickle.dumps(val))
                arts[key] = str(p)
        return arts

    def _restore(self, task_dir: Path, ctx: dict) -> list[str]:
        state = json.loads((task_dir / "state.json").read_text(encoding="utf-8"))
        done = list(state.get("stages_done", []))
        key_stage = {k: s for s, keys in _STAGE_KEYS.items() for k in keys}
        for key, loc in state.get("artifacts", {}).items():
            p = Path(loc)
            if p.suffix == ".pkl" and p.exists():
                ctx[key] = pickle.loads(p.read_bytes())
            elif p.exists():
                ctx[key] = p
            else:
                # 产物缺失：最终产物（srt/视频）必须重产；中间产物仅当
                # 后续待跑阶段仍需它时才回退（wav 在对齐完成后被清理
                # 属正常，不应使已完成阶段失效）
                bad = key_stage.get(key)
                if bad in done:
                    if key in ("srt_path", "out_video"):
                        done = done[:done.index(bad)]
                        continue
                    idx = STAGE_ORDER.index(bad)
                    consumer = (STAGE_ORDER[idx + 1]
                                if idx + 1 < len(STAGE_ORDER) else None)
                    if consumer is None or consumer in done:
                        continue
                    done = done[:done.index(bad)]
        return done

    # ---- 输出锁 ----
    def _lock_path(self) -> Path:
        return self.tasks_root / f"{self.inputs.video.stem}_subtitled.mp4.lock"

    def _acquire_lock(self):
        fh = open(self._lock_path(), "w")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise OutputLocked(
                f"输出目标已被其他任务占用: {self.inputs.output_dir}")
        self._lock_fh = fh

    def _release_lock(self):
        if self._lock_fh is not None:
            fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            self._lock_fh.close()
            self._lock_fh = None

    # ---- 清理与报告 ----
    def _cleanup_temp(self, ctx: dict):
        task_dir = ctx.get("task_dir")
        if task_dir is not None and Path(task_dir).exists():
            for p in Path(task_dir).glob("*.lp.bin"):
                p.unlink(missing_ok=True)
        wav = ctx.get("wav")
        # 音频仅在对齐完成后才无价值；对齐未完成时保留供恢复复用
        if wav is not None and ctx.get("alignment") is not None:
            Path(wav).unlink(missing_ok=True)

    def _write_final_report(self, ctx: dict, status: str) -> Path:
        report = Path(ctx["output_dir"]) / f"{ctx['stem']}_alignment_report.json"
        alignment = ctx.get("alignment")
        sections = {
            "status": status,
            "engine": alignment.engine if alignment else "none",
            "alignment_meta": alignment.meta if alignment else {},
            "quality": alignment.quality if alignment else {},
            "calibration": ctx["cfg"].quality_thresholds.calibration,
            "data_origin": "synthetic",
            "anomalies": list(alignment.anomalies) if alignment else [],
            "segment_issues": [asdict_like(i) for i in ctx.get("seg_issues", [])],
            "srt_issues": [asdict_like(i) for i in ctx.get("srt_issues", [])],
            "verify_issues": [asdict_like(i) for i in ctx.get("verify_issues", [])],
        }
        write_report(report, sections)
        return report

    # ---- 主流程 ----
    def run(self, progress=None, cancel: threading.Event | None = None
            ) -> TaskResult:
        self._acquire_lock()
        try:
            resume_dir = self._find_resumable()
            task_dir = resume_dir or self.tasks_root / f"{uuid.uuid4().hex[:12]}"
            task_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(self.inputs.video).stem
            ctx = {
                "video": Path(self.inputs.video),
                "script_path": Path(self.inputs.script),
                "script_text": load_script(Path(self.inputs.script)),
                "cfg": self.inputs.cfg,
                "output_dir": Path(self.inputs.output_dir),
                "task_dir": task_dir,
                "stem": stem,
            }
            done: list[str] = []
            if resume_dir is not None:
                done = self._restore(task_dir, ctx)

            state = {"input_sha256": self._fingerprints(),
                     "stages_done": done,
                     "artifacts": {}}
            try:
                self._write_state(task_dir, state)
            except Exception as ex:
                return self._finish(ctx, task_dir, False, Stage.FAILED,
                                    f"state 写入失败（磁盘满/权限）: {ex}")

            n = len(STAGE_ORDER)
            for i, stage in enumerate(STAGE_ORDER):
                if cancel is not None and cancel.is_set():
                    return self._finish(ctx, task_dir, False, Stage.CANCELLED,
                                        "用户取消", cancel_flag=True)
                if stage in done:
                    if progress:
                        progress((i + 1) / n)
                    continue
                try:
                    self.impls[stage](
                        ctx, cancel,
                        progress=(lambda frac, base=i, n=n: progress(
                            (base + frac) / n)) if progress else None)
                except OperationCancelled:
                    return self._finish(ctx, task_dir, False, Stage.CANCELLED,
                                        "用户取消", cancel_flag=True)
                except Exception as ex:
                    return self._finish(ctx, task_dir, False, Stage.FAILED,
                                        f"{stage} 阶段失败: {ex}")
                done.append(stage)
                arts = self._persist_artifacts(task_dir, stage, ctx)
                state["stages_done"] = done
                state["artifacts"].update(arts)
                self._write_state(task_dir, state)
                if progress:
                    progress((i + 1) / n)

            ctx["task_dir"] = task_dir
            report = self._write_final_report(ctx, "done")
            outputs = {"task_dir": task_dir, "report": report}
            for key, name in (("srt_path", "srt"), ("out_video", "video")):
                if ctx.get(key):
                    outputs[name] = Path(ctx[key])
            return TaskResult(ok=True, stage=Stage.DONE, message="完成",
                              outputs=outputs)
        finally:
            self._release_lock()

    def _finish(self, ctx, task_dir, ok, stage: Stage, message,
                cancel_flag=False) -> TaskResult:
        self._cleanup_temp(ctx)
        ctx["task_dir"] = task_dir
        report = None
        try:
            report = self._write_final_report(ctx, stage.value)
        except Exception:
            pass  # 报告尽力而为，失败不掩盖原取消/失败原因
        outputs = {"task_dir": task_dir}
        if report is not None:
            outputs["report"] = report
        if ctx.get("srt_path") and Path(ctx["srt_path"]).exists():
            outputs["srt"] = Path(ctx["srt_path"])
        if ctx.get("out_video") and Path(ctx["out_video"]).exists():
            outputs["video"] = Path(ctx["out_video"])
        return TaskResult(ok=ok, stage=stage, message=message, outputs=outputs)


def asdict_like(obj) -> dict:
    if obj is None:
        return {}
    if is_dataclass(obj):
        return {k: asdict_like(v) for k, v in asdict(obj).items()}
    return obj


def write_alignment_report(task_dir: Path, sections: dict) -> Path:
    p = Path(task_dir) / "alignment_report.json"
    write_report(p, sections)
    return p
