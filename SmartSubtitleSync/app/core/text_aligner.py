"""备用引擎字符级对齐：锚点系统 + banded DP（spec §7.2/§7.3）。

讲稿规范化文本与 ASR 词级转写做字符级 Needleman-Wunsch（带宽限制
|i - j·ratio| ≤ band，复杂度 O(n×band)，禁止无界 O(n·m)）。锚点切窗，
窗内质量不足扩带宽重试（上限 2），仍失败标记 needs_review。

时间语义：ASR 只给词级时间，字符时间一律按 token 内字符比例插值，
estimated=True + strategy="char-proportional"；token 原始起止保留在
raw_score.context，与推导时间分开存储。未匹配片段不伪造时间戳。
"""
import threading
import unicodedata
from array import array
from dataclasses import dataclass

from app.core.errors import OperationCancelled
from app.core.quality import evaluate, passes_global
from app.models.alignment import AlignmentResult, CharSpan, RawScore
from app.utils.config import load_config

MATCH, MISMATCH, GAP_NORM, GAP_ASR = 2, -1, -2, -2
NEG = -(10 ** 9)
MIN_ANCHOR_SIM = 0.5
SPEED_MIN, SPEED_MAX = 0.1, 30.0  # 字符/秒，混排宽松界（未校准）

_DEFAULTS = {"band": 40, "min_match_rate": 0.6}


@dataclass
class Anchor:
    """锚点：规范化 DP 流位置 × ASR DP 流位置 + 局部相似度。"""
    norm_pos: int
    asr_pos: int
    similarity: float


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _norm_stream(norm):
    """规范化文本 → [(字符, norm_idx)]，标点不入 DP 流。"""
    return [(ch, i) for i, ch in enumerate(norm.normalized)
            if not _is_punct(ch)]


def _asr_stream(asr):
    """ASR token 展平 → [(字符, (seg_idx, tok_idx), token 内序号)]，标点不入流。"""
    out = []
    for si, seg in enumerate(asr.segments):
        for ti, tok in enumerate(seg.tokens):
            ci = 0
            for ch in tok.text:
                if _is_punct(ch):
                    continue
                out.append((ch, (si, ti), ci))
                ci += 1
    return out


def _token_of(asr, ref):
    si, ti = ref
    return asr.segments[si].tokens[ti]


def build_anchor_candidates(norm, asr) -> list[Anchor]:
    """候选锚点：ASR 段首 × 讲稿标点边界，局部窗口 difflib 相似度（多源）。

    含首尾哨兵 (0,0) 与 (n,m)；每个 ASR 段首取相似度最高的讲稿边界。
    """
    import difflib

    nc = _norm_stream(norm)
    ac = _asr_stream(asr)
    n_text = "".join(c for c, _ in nc)
    a_text = "".join(c for c, _, _ in ac)

    # 讲稿侧边界：强标点后的首个 DP 流位置
    bounds = [0]
    pi = 0
    text = norm.normalized
    for i, ch in enumerate(text):
        if _is_punct(ch):
            continue
        if i > 0 and text[i - 1] in "。！？；，":
            bounds.append(pi)
        pi += 1
    bounds = sorted(set(b for b in bounds if b < len(nc)))

    # ASR 段首（DP 流坐标）
    seg_starts = set()
    j = 0
    for seg in asr.segments:
        first = True
        for tok in seg.tokens:
            for ch in tok.text:
                if _is_punct(ch):
                    continue
                if first:
                    seg_starts.add(j)
                    first = False
                j += 1

    W = 10
    cands = [Anchor(0, 0, 1.0), Anchor(len(nc), len(ac), 1.0)]
    for jp in sorted(seg_starts):
        if jp == 0:
            continue
        a_win = a_text[max(0, jp - W):jp + W]
        best = None
        for ip in bounds:
            if ip == 0:
                continue
            r = difflib.SequenceMatcher(
                None, n_text[max(0, ip - W):ip + W], a_win).ratio()
            if best is None or r > best.similarity:
                best = Anchor(ip, jp, r)
        if best is not None:
            cands.append(best)
    return cands


def score_anchors(cands, norm, asr) -> list[Anchor]:
    """锚点筛选：difflib 相似度下限 + 单调 + 速度区间（spec §7.2 步骤 2）。

    首尾哨兵 (0,0)/(n,m) 恒保留；越界坐标候选丢弃。
    """
    nc = _norm_stream(norm)
    ac = _asr_stream(asr)
    n_len, a_len = len(nc), len(ac)
    times = [_token_of(asr, ref).t0 for _, ref, _ in ac]
    kept: list[Anchor] = []
    for a in sorted(cands, key=lambda x: (x.norm_pos, x.asr_pos)):
        if a.norm_pos == 0 and a.asr_pos == 0:
            if not kept:
                kept.append(a)
            continue
        if not (0 < a.norm_pos < n_len) or not (0 < a.asr_pos < a_len):
            continue  # 末哨兵与越界候选循环外统一处理
        if a.similarity < MIN_ANCHOR_SIM:
            continue
        if kept and (a.norm_pos <= kept[-1].norm_pos
                     or a.asr_pos <= kept[-1].asr_pos):
            continue
        if kept:
            dt = times[a.asr_pos] - times[kept[-1].asr_pos]
            if dt <= 0:
                continue
            speed = (a.norm_pos - kept[-1].norm_pos) / dt
            if not SPEED_MIN <= speed <= SPEED_MAX:
                continue
        kept.append(a)
    kept.append(Anchor(n_len, a_len, 1.0))
    return kept


def banded_dp(norm_text: str, asr_text: str, band: int,
              start_pair: tuple[int, int], end_pair: tuple[int, int]):
    """带宽限制 Needleman-Wunsch（spec §7.2 步骤 3）。

    窗口 [start_pair, end_pair) 内全局对齐，|i - j·ratio| ≤ band，
    match+2 / mismatch-1 / gap-2。返回字符级操作序列（按讲稿顺序）：
    ("match"|"mismatch", norm_idx, asr_idx) / ("gap_norm", i, None) /
    ("gap_asr", None, j)。索引为传入文本的绝对下标。
    """
    i0, j0 = start_pair
    i1, j1 = end_pair
    n, m = i1 - i0, j1 - j0
    if n < 0 or m < 0:
        raise ValueError("end_pair 在 start_pair 之前")
    if n == 0 and m == 0:
        return []
    if m == 0:
        return [("gap_norm", i0 + k, None) for k in range(n)]
    if n == 0:
        return [("gap_asr", None, j0 + k) for k in range(m)]

    ratio = n / m
    prev = [NEG] * (m + 1)
    prev[0] = 0
    jlo0 = 0
    jhi0 = min(m, int(band / ratio) + 1)
    for j in range(1, jhi0 + 1):
        prev[j] = GAP_ASR * j
    jlos = [jlo0]
    jhis = [jhi0]
    oprows = [array("b", [2] * (jhi0 - jlo0 + 1))]  # 行 0：仅 gap_asr 可达

    for i in range(1, n + 1):
        # |i - j·ratio| ≤ band ⟺ (i-band)/ratio ≤ j ≤ (i+band)/ratio
        jlo = max(0, int((i - band) / ratio) - 1)
        jhi = min(m, int((i + band) / ratio) + 1)
        jlos.append(jlo)
        jhis.append(jhi)
        cur = [NEG] * (m + 1)
        orow = array("b", bytes(jhi - jlo + 1))
        ci = norm_text[i0 + i - 1]
        for j in range(jlo, jhi + 1):
            best, op = NEG, 0
            if j >= 1:
                d = prev[j - 1]
                if d > NEG // 2:
                    s = d + (MATCH if ci == asr_text[j0 + j - 1] else MISMATCH)
                    if s > best:
                        best, op = s, 0
            u = prev[j]
            if u > NEG // 2 and u + GAP_NORM > best:
                best, op = u + GAP_NORM, 1
            if j >= 1 and j - 1 >= jlo:
                l = cur[j - 1]
                if l > NEG // 2 and l + GAP_ASR > best:
                    best, op = l + GAP_ASR, 2
            cur[j] = best
            orow[j - jlo] = op
        prev = cur
        oprows.append(orow)

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i == 0:
            ops.append(("gap_asr", None, j0 + j - 1))
            j -= 1
            continue
        op = oprows[i][j - jlos[i]]
        if op == 0:
            a, b = i0 + i - 1, j0 + j - 1
            ops.append(("match" if norm_text[a] == asr_text[b] else "mismatch",
                        a, b))
            i, j = i - 1, j - 1
        elif op == 1:
            ops.append(("gap_norm", i0 + i - 1, None))
            i -= 1
        else:
            ops.append(("gap_asr", None, j0 + j - 1))
            j -= 1
    ops.reverse()
    return ops


def _interp(tok, ci, n_chars):
    """token 内字符比例插值：字符 [ci, ci+1) 的起止时间。"""
    span = tok.t1 - tok.t0
    return (tok.t0 + span * (ci / n_chars),
            tok.t0 + span * ((ci + 1) / n_chars))


def align_script_to_asr(norm, asr, thresholds, cancel) -> AlignmentResult:
    """讲稿 × ASR → CharSpan（备用引擎入口，spec §7.2-7.3 全流程）。"""
    if cancel is not None and cancel.is_set():
        raise OperationCancelled()
    th = dict(_DEFAULTS)
    th.update(thresholds or {})

    nc = _norm_stream(norm)
    ac = _asr_stream(asr)
    n_text = "".join(c for c, _ in nc)
    a_text = "".join(c for c, _, _ in ac)
    anchors = score_anchors(build_anchor_candidates(norm, asr), norm, asr)

    # token 可对齐字符数（插值分母，一次算好）
    tok_lens = {}
    for si, seg in enumerate(asr.segments):
        for ti, tok in enumerate(seg.tokens):
            tok_lens[(si, ti)] = sum(1 for ch in tok.text if not _is_punct(ch))

    char_out: dict[int, tuple] = {}   # norm_idx -> (t0, t1, score, ctx)
    failed_norm_idx: set[int] = set()  # 窗口重试穷尽仍未匹配
    windows_meta = []
    for a1, a2 in zip(anchors, anchors[1:]):
        if cancel is not None and cancel.is_set():
            raise OperationCancelled()
        band = int(th["band"])
        attempts = []
        ops = []
        rate = 0.0
        for _attempt in range(3):  # 初次 + 扩带宽重试上限 2
            ops = banded_dp(n_text, a_text, band,
                            (a1.norm_pos, a1.asr_pos), (a2.norm_pos, a2.asr_pos))
            matched = sum(1 for op in ops if op[0] == "match")
            denom = max(1, a2.norm_pos - a1.norm_pos)
            rate = matched / denom
            attempts.append({"band": band, "match_rate": round(rate, 3)})
            if rate >= th["min_match_rate"]:
                break
            band *= 2
        window_failed = attempts[-1]["match_rate"] < th["min_match_rate"]
        for op, i, j in ops:
            if op in ("match", "mismatch"):
                norm_idx = nc[i][1]
                ch, ref, ci = ac[j]
                tok = _token_of(asr, ref)
                nch = tok_lens.get(ref) or 1
                t0, t1 = _interp(tok, ci, nch)
                char_out[norm_idx] = (t0, t1,
                                      MATCH if op == "match" else MISMATCH,
                                      {"token_text": tok.text,
                                       "token_t0": tok.t0, "token_t1": tok.t1})
            elif op == "gap_norm":
                failed_norm_idx.add(nc[i][1])
        windows_meta.append({
            "norm_range": [a1.norm_pos, a2.norm_pos],
            "asr_range": [a1.asr_pos, a2.asr_pos],
            "retries": len(attempts) - 1,
            "attempts": attempts,
            "failed": window_failed,
        })

    spans: list[CharSpan] = []
    for i, ch in enumerate(norm.normalized):
        orig_start, orig_end = norm.orig_range_of(i, i + 1)
        if _is_punct(ch):
            spans.append(CharSpan(orig_start, orig_end, None, None))
            continue
        got = char_out.get(i)
        if got is not None:
            t0, t1, score, ctx = got
            spans.append(CharSpan(
                orig_start, orig_end, t0, t1,
                raw_score=RawScore("whisper", "dp_op", score, context=ctx),
                method="whisper_dp", estimated=True,
                estimate_strategy="char-proportional"))
        else:
            span = CharSpan(orig_start, orig_end, None, None, method="whisper_dp")
            span.needs_review = True
            span.review_reason = "unmatched" if i not in failed_norm_idx \
                else "band_exhausted"
            spans.append(span)

    audio_dur = max((t.t1 for seg in asr.segments for t in seg.tokens),
                    default=0.0)
    cfg = load_config()
    effective = sum(1 for s in spans if s.method != "")  # 标点不计入分母
    qr = evaluate(spans, effective, audio_dur, "whisper_dp",
                  cfg.quality_thresholds.whisper)
    return AlignmentResult(
        spans=spans, engine="whisper_dp", status="FALLBACK_PARTIAL",
        quality=qr.metrics,
        meta={"anchors": [[a.norm_pos, a.asr_pos, round(a.similarity, 3)]
                          for a in anchors],
              "dp_windows": windows_meta,
              "params": th, "model_name": asr.model_name},
    )
