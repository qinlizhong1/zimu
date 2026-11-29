"""步骤③后的发布物料生成：60 个吸引人的标题 + 5 版 150-250 字总结 → 标题与总结.txt。

LLM：DeepSeek（OpenAI 兼容）。配置读取顺序：本项目 workflow.publish_deepseek
（可选覆盖）→ v2 的 ~/.video_translator/config.yaml engines.deepseek。
失败语义：无 key / 网络失败 / 重试后仍不达标 → 返回 (None, 原因列表)，
不影响成片；数量 shortfall 只记 note，不伪造补齐。
"""
import json
import os
import re
import threading
from pathlib import Path

SEPARATOR = "_" * 40
N_TITLES = 60
N_SUMMARIES = 5
SUMMARY_MIN, SUMMARY_MAX = 150, 250

_TITLE_STYLES = [
    "悬念式（留钩子，让人忍不住点开）",
    "数字式（用具体数字制造冲击力）",
    "反常识式（颠覆直觉认知）",
    "利益式（点明观众能获得什么）",
    "提问式（直接抛出观众关心的问题）",
]


def _expand_env(v: str) -> str:
    """v2 同语义：${VAR} 展开为环境变量值，未设置的替换为空串。"""
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), v)


def load_deepseek_config(override: dict | None = None,
                         path: Path | None = None) -> dict:
    """api_key/base_url/model；本项目覆盖 → v2 config.yaml。无 key 返回空 dict。"""
    cfg = {"api_key": "", "base_url": "", "model": ""}
    v2 = Path(path) if path is not None else \
        Path("~/.video_translator/config.yaml").expanduser()
    if v2.exists():
        try:
            import yaml
            eng = (yaml.safe_load(v2.read_text(encoding="utf-8")) or {}
                   ).get("engines", {}).get("deepseek", {})
            cfg.update({k: _expand_env(str(eng.get(k, "") or cfg[k]))
                        for k in cfg})
        except Exception:  # noqa: BLE001 配置读不了按缺失处理
            pass
    if override:
        cfg.update({k: v for k, v in override.items() if v})
    return cfg


def _make_client(cfg: dict):
    if not cfg.get("api_key"):
        return None
    from openai import OpenAI
    return OpenAI(api_key=cfg["api_key"],
                  base_url=cfg.get("base_url") or "https://api.deepseek.com/v1")


def _chat(client, model: str, system: str, user: str, temperature: float,
          max_tokens: int) -> str:
    resp = client.chat.completions.create(
        model=model, messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}],
        temperature=temperature, max_tokens=max_tokens, timeout=120)
    return resp.choices[0].message.content or ""


def _extract_list(text: str, key: str | None = None) -> list[str]:
    """从模型输出提取字符串列表（容忍代码围栏/前后说明/dict 包裹）。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[[\s\S]*\]", text)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
    if isinstance(data, dict) and key:
        data = data.get(key, [])
    if not isinstance(data, list):
        return []
    return [str(x).strip() for x in data if isinstance(x, (str, int, float))
            and str(x).strip()]


def _char_count(s: str) -> int:
    return sum(1 for c in s if not c.isspace())


_LEADING_NUM = re.compile(r"^\s*\d{1,3}[.、）)](?=\s|[^\d\s])\s*")


def _valid_titles(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in items:
        # 只剥“数字+分隔符+非数字”的编号前缀；“3.5 毫米”这类内容开头不动
        t = _LEADING_NUM.sub("", t.strip()).strip()
        if not t or len(t) > 40 or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def generate_titles(client, text: str, cancel=None, model="deepseek-chat") -> list[str]:
    system = ("你是短视频标题专家，为中文技术科普视频写爆款标题。"
              "只输出 JSON：一个包含 60 个标题字符串的数组，不要任何其他文字。")
    styles = "；".join(f"{i+1}.{s}" for i, s in enumerate(_TITLE_STYLES))
    user = (f"根据下面的文章，写 {N_TITLES} 个对读者有吸引力、有爆点的标题。要求：\n"
            f"- 风格混合（各约 12 个）：{styles}\n"
            f"- 每个标题 ≤30 字，彼此不重复，忠于文章内容不虚构\n"
            f"- 输出 JSON 数组，恰好 {N_TITLES} 个字符串\n\n文章：\n{text}")
    best: list[str] = []
    for _ in range(3):
        if cancel is not None and cancel.is_set():
            break
        try:
            got = _valid_titles(_extract_list(
                _chat(client, model, system, user, 0.9, 3000)))
        except Exception:  # noqa: BLE001 单次失败重试
            continue
        if len(got) > len(best):
            best = got
        if len(best) >= N_TITLES:
            return best[:N_TITLES]
    return best


_SUMMARY_PREFIX = re.compile(
    r"^(版本[一二三四五1-5]|总结[版本]*[一二三四五1-5]?|版[1-5])[：:.\s]*")


def _clean_summary(s: str) -> str:
    return _SUMMARY_PREFIX.sub("", s.strip()).strip()


def generate_summaries(client, text: str, cancel=None,
                       model="deepseek-chat") -> tuple[list[str], list[str]]:
    """返回 (合格总结列表, 诊断信息)。字数锚定 170-230（目标区间中部）。"""
    system = ("你是短视频文案专家。只输出 JSON：一个包含 5 个总结字符串的数组，"
              "不要任何其他文字。")
    base = (f"根据下面的文章写 {N_SUMMARIES} 个不同版本的总结，每版 170-230 字"
            "（按不含空白的字符数严格计数）。要求：\n"
            "- 五版角度不同：内容主线概括 / 观众收获 / 关键问题与解答 / "
            "故事化引入 / 金句收尾\n"
            "- 必须具体点出文章的实际主题与关键概念（至少 3 个文中具体名词），"
            "禁止“文章围绕一个核心议题”“介绍了相关内容”这类空泛表述\n"
            "- 客观忠于原文，不编造数据与结论\n"
            "- 每版是一段完整文本：不要“版本一：”等标注、不要小标题、不要换行分段\n"
            f"- 输出 JSON 数组，恰好 {N_SUMMARIES} 个字符串\n\n文章：\n{text}")
    valid: list[str] = []
    diag: list[str] = []
    last_counts: list[int] = []
    for attempt in range(4):
        if cancel is not None and cancel.is_set():
            break
        user = base
        if attempt > 0 and last_counts:
            user += (f"\n\n注意：你上一次输出各版字数（不含空白）为 {last_counts}，"
                     "未全部落在 150-250 区间。请重新严格控制每版 170-230 字。")
        try:
            raw = _chat(client, model, system, user, 0.6, 3000)
        except Exception as ex:  # noqa: BLE001
            diag.append(f"第{attempt + 1}次调用失败: {ex}")
            continue
        items = _extract_list(raw)
        if not items:
            diag.append(f"第{attempt + 1}次输出解析失败: {raw[:80]!r}")
            last_counts = []
            continue
        last_counts = [_char_count(_clean_summary(s)) for s in items]
        for s in items:
            s = _clean_summary(s)
            if SUMMARY_MIN <= _char_count(s) <= SUMMARY_MAX and s not in valid:
                valid.append(s)
        if len(valid) >= N_SUMMARIES:
            break
    return valid[:N_SUMMARIES], diag


def build_content(titles: list[str], summaries: list[str]) -> str:
    parts = [f"{i}. {t}" for i, t in enumerate(titles, 1)]
    for s in summaries:
        parts.append(SEPARATOR)
        parts.append(s)
    return "\n".join(parts) + "\n"


def load_chinese_text(zh_json: Path) -> str:
    import json as _json
    rows = _json.loads(Path(zh_json).read_text(encoding="utf-8"))
    return "".join(str(r.get("translation") or "") for r in rows).strip()


def generate_publish_materials(task_dir: Path, zh_json: Path,
                               cancel: threading.Event | None = None,
                               client=None, cfg_override: dict | None = None,
                               ) -> tuple[Path | None, list[str]]:
    """生成 标题与总结.txt。返回 (文件路径或 None, notes)。"""
    task_dir = Path(task_dir)
    notes: list[str] = []
    model = "deepseek-chat"
    if client is None:
        cfg = load_deepseek_config(cfg_override)
        client = _make_client(cfg)
        if client is None:
            return None, ["未配置 DeepSeek API key（~/.video_translator/config.yaml），"
                          "跳过标题总结生成"]
        model = cfg.get("model") or model
    text = load_chinese_text(zh_json)
    if not text:
        return None, ["input_zh.json 无中文译文，跳过标题总结生成"]

    titles = generate_titles(client, text, cancel, model)
    if len(titles) < N_TITLES:
        notes.append(f"标题生成 {len(titles)}/{N_TITLES}（重试后未补齐）")
    if not titles:
        return None, notes + ["标题生成失败，未写出文件"]
    if cancel is not None and cancel.is_set():
        return None, notes + ["已取消"]

    summaries, diag = generate_summaries(client, text, cancel, model)
    if len(summaries) < N_SUMMARIES:
        notes.append(f"总结生成 {len(summaries)}/{N_SUMMARIES}（重试后未补齐）")
        if diag:
            notes.append(diag[-1])

    out = task_dir / "标题与总结.txt"
    out.write_text(build_content(titles, summaries), encoding="utf-8")
    return out, notes
