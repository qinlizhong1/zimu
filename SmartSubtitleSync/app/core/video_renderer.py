"""视频烧录：环境自检 + 合成 + 输出验证（spec §11）。

自检六项：ffmpeg/ffprobe 可执行、subtitles 滤镜（libass）、字体存在、
1s 黑底中文字幕冒烟烧录（signalstats YAVG 证明像素实际变化）、
ForceStyle 解析（捕获 libass 告警）、失败项附修复指引。
烧录解析 -progress pipe:1 真实进度；取消终止进程树；输出唯一化。
"""
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

from app.core.errors import OperationCancelled
from app.core.media_probe import ProbeError, probe
from app.core.timeline_validator import Issue
from app.utils.ffmpeg import ffmpeg_bin, ffprobe_bin

# 仅匹配失败语义；libass 的 fontselect 成功选择日志（"-> 字体文件"）非错误
_LIBASS_ERRORS = ("fontselect: failed", "failed to find", "Font not found",
                  "libass: error")


def _libass_error_line(stderr: str) -> str:
    """返回首条真正的 libass 失败日志行；成功选择/整形日志返回空串。"""
    return next((line for line in stderr.splitlines()
                 if any(k in line for k in _LIBASS_ERRORS)), "")


@dataclass
class BurnStyle:
    """字号语义：单字高 = 画面短边 × font_width_ratio（横竖屏物理字号一致；
    ASS FontSize 按 PlayResY=288 换算，渲染像素 = FontSize × H/288）。"""
    font: str = "Hiragino Sans GB"
    font_width_ratio: float = 0.05
    primary_color: str = "&H00FFFFFF"
    outline_color: str = "&H00000000"
    outline_width: int = 2
    margin_v: int = 40

    def ass_font_size(self, width: int, height: int) -> int:
        if width <= 0 or height <= 0:
            return 24
        short_side = min(width, height)
        return round(self.font_width_ratio * short_side * 288 / height)

    def force_style(self, width: int, height: int) -> str:
        return (f"FontName={self.font},"
                f"FontSize={self.ass_font_size(width, height)},"
                f"PrimaryColour={self.primary_color},"
                f"OutlineColour={self.outline_color},"
                f"Outline={self.outline_width},MarginV={self.margin_v}")


@dataclass
class CheckItem:
    name: str
    ok: bool
    detail: str = ""
    guidance: str = ""


@dataclass
class CheckReport:
    items: list[CheckItem] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(i.ok for i in self.items)

    @property
    def failures(self) -> list[CheckItem]:
        return [i for i in self.items if not i.ok]


def _run(cmd, timeout=60):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def escape_filter_path(p) -> str:
    """libavfilter 路径转义：'\\' → '\\\\'、':' → '\\:'、"'" → "\\'"，整体加引号。"""
    s = str(p)
    s = s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return f"'{s}'"


def check_env(style: BurnStyle | None = None) -> CheckReport:
    style = style or BurnStyle()
    rep = CheckReport()

    for tool, bin_name in (("ffmpeg", ffmpeg_bin()), ("ffprobe", ffprobe_bin())):
        found = shutil.which(tool) or (Path(bin_name).exists() and bin_name)
        rep.items.append(CheckItem(
            tool, bool(found), detail=found or "不在 PATH",
            guidance="" if found else f"brew install {tool}"))

    filt = _run([ffmpeg_bin(), "-hide_banner", "-filters"])
    has_sub = "subtitles" in filt.stdout
    rep.items.append(CheckItem(
        "subtitles_filter", has_sub,
        detail="subtitles 滤镜可用（libass 编译内）" if has_sub
               else "ffmpeg 缺 subtitles 滤镜/libass",
        guidance="" if has_sub else "brew reinstall ffmpeg"))

    fc = shutil.which("fc-list")
    font_ok = False
    font_detail = "fc-list 不可用"
    if fc:
        listing = _run([fc])
        font_ok = style.font in listing.stdout
        font_detail = f"字体 {style.font} " + ("存在" if font_ok else "未找到")
    rep.items.append(CheckItem(
        "font", font_ok, detail=font_detail,
        guidance="" if font_ok else
                  f"安装字体 {style.font} 或 brew install fontconfig"))

    smoke_ok, yavg, libass_err = _smoke_burn(style)
    rep.items.append(CheckItem(
        "smoke_burn", smoke_ok,
        detail=f"黑底中文字幕冒烟烧录 YAVG={yavg:.1f}（阈值 40）",
        guidance="" if smoke_ok else "ffmpeg/libass/字体渲染异常，检查上面各项"))
    rep.items.append(CheckItem(
        "force_style", smoke_ok and not libass_err,
        detail="ForceStyle 参数解析正常" if smoke_ok and not libass_err
               else f"ForceStyle/libass 告警: {libass_err or '烧录失败'}",
        guidance="" if smoke_ok and not libass_err else
                  "检查字体名与 ASS 颜色格式（&H00BBGGRR）"))
    return rep


def _smoke_burn(style: BurnStyle) -> tuple[bool, float, str]:
    """1s 黑底 + 大号中文字幕 → YAVG>40 证明文字渲染为像素。"""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        black = td / "black.mp4"
        r = _run([ffmpeg_bin(), "-y", "-f", "lavfi",
                  "-i", "color=black:s=320x240:r=10:d=1",
                  "-c:v", "libx264", "-preset", "ultrafast",
                  "-pix_fmt", "yuv420p", str(black)])
        if r.returncode != 0:
            return False, 0.0, r.stderr[-200:]
        srt = td / "smoke.srt"
        srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n字体渲染自检\n",
                       encoding="utf-8")
        out = td / "smoke.mp4"
        smoke_style = BurnStyle(font=style.font, font_width_ratio=0.5,
                                margin_v=0, outline_width=2)
        vf = (f"subtitles={escape_filter_path(srt)}"
              f":force_style='{smoke_style.force_style(320, 240)}'")
        r = _run([ffmpeg_bin(), "-y", "-i", str(black), "-vf", vf,
                  "-c:v", "libx264", "-preset", "ultrafast",
                  "-pix_fmt", "yuv420p", str(out)])
        if r.returncode != 0:
            return False, 0.0, r.stderr[-200:]
        err = _libass_error_line(r.stderr)
        m = _run([ffmpeg_bin(), "-i", str(out),
                  "-vf", "signalstats,metadata=print:key=lavfi.signalstats.YAVG",
                  "-f", "null", "-"])
        yavgs = [float(x) for x in
                 re.findall(r"YAVG=([0-9.]+)", m.stderr + m.stdout)]
        yavg = max(yavgs) if yavgs else 0.0
        return yavg > 40.0, yavg, err


def _unique_output(p: Path) -> Path:
    if not p.exists():
        return p
    stem, suffix = p.stem, p.suffix
    parent = p.parent
    n = 2
    while (parent / f"{stem}-{n}{suffix}").exists():
        n += 1
    return parent / f"{stem}-{n}{suffix}"


def _progress_frac(line: str, duration: float) -> float | None:
    """解析 ffmpeg -progress 的 out_time_us 行 → 进度分数。

    首帧处理前 ffmpeg 会发 N/A；未知值/无时长返回 None 而非崩溃。
    """
    if not line.startswith("out_time_us=") or duration <= 0:
        return None
    raw = line.split("=", 1)[1]
    if not raw.isdigit():
        return None
    return min(int(raw) / 1e6 / duration, 1.0)


def burn(video: Path, srt: Path, out: Path, style: BurnStyle, crf: int = 20,
         progress=None, cancel: threading.Event | None = None) -> Path:
    """烧录字幕（MP4/H.264/AAC），进度真实（out_time/时长），取消终止进程。"""
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    video, srt = Path(video), Path(srt)
    if not video.exists():
        raise FileNotFoundError(video)
    if not srt.exists():
        raise FileNotFoundError(srt)
    out = _unique_output(Path(out))
    out.parent.mkdir(parents=True, exist_ok=True)

    info = probe(video)
    duration = info.container_duration
    vf = (f"subtitles={escape_filter_path(srt.resolve())}"
          f":force_style='{style.force_style(info.width, info.height)}'")
    cmd = [ffmpeg_bin(), "-y", "-nostats", "-loglevel", "error",
           "-progress", "pipe:1", "-i", str(video),
           "-vf", vf, "-c:v", "libx264", "-crf", str(crf),
           "-preset", "medium", "-c:a", "aac", str(out)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel is not None and cancel.is_set():
                raise OperationCancelled()
            frac = _progress_frac(line.strip(), duration)
            if frac is not None and progress:
                progress(frac)
    except OperationCancelled:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if out.exists():
            out.unlink()
        raise
    stderr = proc.stderr.read() if proc.stderr else ""
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 烧录失败({proc.returncode}): {stderr[-300:]}")
    if progress:
        progress(1.0)
    return out


def verify_output(out: Path, src_info, abs_tol: float = 1.0,
                  rel_tol: float = 0.02) -> list[Issue]:
    """输出验证：时长双阈值（差 ≤ max(1s, 2%)）、分辨率/帧率一致、流完整。"""
    issues: list[Issue] = []
    out = Path(out)
    if not out.exists():
        return [Issue("OUTPUT_MISSING", "error", None, f"输出不存在: {out}")]
    try:
        info = probe(out)
    except (ProbeError, Exception) as ex:
        return [Issue("OUTPUT_UNREADABLE", "error", None,
                      f"输出不可读/探测失败: {ex}")]
    tol = max(abs_tol, rel_tol * src_info.container_duration)
    diff = abs(info.container_duration - src_info.container_duration)
    if diff > tol:
        issues.append(Issue(
            "DURATION_MISMATCH", "error", None,
            f"时长差 {diff:.2f}s（源 {src_info.container_duration:.2f}s → "
            f"出 {info.container_duration:.2f}s，容差 {tol:.2f}s）"))
    if (info.width, info.height) != (src_info.width, src_info.height):
        issues.append(Issue(
            "RESOLUTION_MISMATCH", "error", None,
            f"分辨率不一致: 源 {src_info.width}x{src_info.height} → "
            f"出 {info.width}x{info.height}"))
    if abs(info.fps - src_info.fps) > 1.0:
        issues.append(Issue(
            "FPS_MISMATCH", "error", None,
            f"帧率不一致: 源 {src_info.fps:.2f} → 出 {info.fps:.2f}"))
    if info.audio_streams < src_info.audio_streams:
        issues.append(Issue(
            "STREAM_MISSING", "error", None,
            f"音频流缺失: 源 {src_info.audio_streams} → 出 {info.audio_streams}"))
    return issues
