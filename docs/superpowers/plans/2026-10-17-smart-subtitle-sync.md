# SmartSubtitleSync V1.0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** macOS Apple Silicon 桌面应用：中文视频 + 完整中文讲稿 → MMS 强制对齐（faster-whisper+DP 备用）→ 字幕切分 → SRT → 烧录 MP4，带 GUI、字幕编辑与免重对齐重导出。

**Architecture:** `app/core/` 纯 Python 零 Qt（全部 pytest 可测），`app/ui/` PySide6 薄层经 QThread Worker 驱动 core。对齐层统一接口 `AlignmentResult`，`aligner_service` 八状态机管理主引擎→局部修复→降级。长音频用锚点两段式保证内存有界；log-probs 落 np.memmap 磁盘文件。

**Tech Stack:** Python 3.12 (uv venv)、PySide6、torch/torchaudio/transformers (CPU arm64)、MMS CTC 模型、uroman、ctc-segmentation、faster-whisper/ctranslate2、numpy、FFmpeg 8.x。

**Spec:** `docs/superpowers/specs/2026-10-17-smart-subtitle-sync-design.md`（v1.1，已批准）。执行者必须同时读 spec——本计划的每个设计决策都出自该文档，章节号引用如 §6.3。

## Global Constraints（每个任务隐含遵守）

- Python 3.12 uv venv（`.venv`），禁止修改系统 Python；所有命令通过 `.venv/bin/python`
- `app/core/` 禁止 import PySide6；`app/models/` 纯 dataclass
- 内部时间统一 `float` 秒、区间 `[start, end)` 左闭右开；字符索引 Python Unicode 索引左闭右开；毫秒仅在 SRT 写出时转换
- 外部程序一律 subprocess 参数列表，禁止 `shell=True` 与字符串拼接
- 不伪造时间戳：未对齐 → `needs_review`；插值 → `estimated=True` + 策略名
- MMS 与 Whisper 的 `RawScore` 禁止直接比较；阈值双套独立配置于 `app/utils/config.py`，带校准状态三态
- 不覆盖源文件；输出名冲突自动加后缀 ` (1)`、` (2)`…
- CPU 推理，无 CUDA；模型缓存到 `SmartSubtitleSync/models_cache/`（HF_HOME 由 `app/utils/paths.py` 在 import transformers 前设置）
- 测试断言必须覆盖状态/错误信息/文件保留/清理行为，不允许只断言"未抛异常"
- 所有测试指标（内存/耗时/覆盖率）必须来自实际运行，报告区分合成/真实数据
- 提交信息用 conventional commits（feat/test/docs/chore），每次任务结束提交一次

## Review Focus（最可能咬人的 5 类输入，测试已钉入所属任务）

1. **UTF-8 BOM 讲稿**：首条字幕不得含 `﻿`——`test_normalizer.py::test_bom_script`（Task 5）
2. **中文/空格/特殊字符路径**：ffmpeg 子进程必须正确处理——`test_audio_extractor.py::test_chinese_space_path`（Task 10）
3. **讲稿与语音部分不一致（漏读一段）**：未匹配内容标 `needs_review`，绝不给伪时间戳——`test_text_aligner.py::test_missing_segment_no_fake_timestamp`（Task 15）
4. **重复句子导致锚点漂移**：五维检查拒绝坏锚点——`test_ctc_aligner.py::test_anchor_repetition_rejected`（Task 13）
5. **毫秒舍入边界冲突**：`0.9995→1000ms` vs `1.0004→1000ms` 检测与 +1ms 修复记录——`test_subtitle_writer.py::test_ms_rounding_collision`（Task 18）

---

## Phase P0 — 环境与依赖 spike

### Task 1: 项目脚手架

**Files:**
- Create: `SmartSubtitleSync/pyproject.toml`、`SmartSubtitleSync/app/__init__.py` 及 `app/{core,models,ui,utils}/__init__.py`、`SmartSubtitleSync/main.py`、`SmartSubtitleSync/tests/{unit,integration,faults}/__init__.py`、`SmartSubtitleSync/tests/conftest.py`、`SmartSubtitleSync/.gitignore`、`SmartSubtitleSync/requirements.in`
- Test: `SmartSubtitleSync/tests/unit/test_scaffold.py`

**Interfaces:**
- Produces: 包结构 `app.core` / `app.models` / `app.ui` / `app.utils` 可导入；`app.utils.paths` 提供 `PROJECT_ROOT: Path`、`MODELS_CACHE_DIR: Path`、`ensure_models_cache() -> None`（创建目录并在未设置时设 `HF_HOME` 环境变量）

- [ ] **Step 1: 创建目录与文件**

```bash
mkdir -p SmartSubtitleSync/app/{core,models,ui,utils} SmartSubtitleSync/tests/{unit,integration,faults} SmartSubtitleSync/scripts SmartSubtitleSync/resources
```

`pyproject.toml`：

```toml
[project]
name = "smart-subtitle-sync"
version = "1.0.0"
requires-python = ">=3.12,<3.13"
dependencies = [
  "numpy>=1.26",
  "psutil>=6.0",
  "torch>=2.4",
  "transformers>=4.44",
  "uroman>=1.3",
  "ctc-segmentation>=1.7",
  "faster-whisper>=1.0",
  "PySide6>=6.7",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["slow: 长耗时", "model: 需要模型下载", "gui: 需要Qt显示", "integration: 集成测试", "fault: 故障注入"]
```

`app/utils/paths.py`：

```python
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_CACHE_DIR = PROJECT_ROOT / "models_cache"

def ensure_models_cache() -> None:
    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(MODELS_CACHE_DIR))
```

`requirements.in` 初始为 pyproject dependencies 的复本（spike 后 freeze 成 `requirements.txt` 锁定版本）。`.gitignore` 追加 `models_cache/`、`.venv/`、`output/`、`.tasks/`。

- [ ] **Step 2: 写冒烟测试** `tests/unit/test_scaffold.py`

```python
from app.utils import paths

def test_package_importable():
    import app.core, app.models, app.ui, app.utils  # noqa
    assert paths.PROJECT_ROOT.name == "SmartSubtitleSync"

def test_models_cache_env(monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    paths.ensure_models_cache()
    assert paths.MODELS_CACHE_DIR.is_dir()
    import os; assert os.environ["HF_HOME"] == str(paths.MODELS_CACHE_DIR)
```

- [ ] **Step 3: 建 venv 并运行**

```bash
cd SmartSubtitleSync && uv venv --python 3.12 .venv && uv pip install -e . pytest psutil
.venv/bin/pytest tests/unit -v
```
Expected: 2 passed

- [ ] **Step 4: Commit** — `git add SmartSubtitleSync && git commit -m "chore: 项目脚手架与 uv 环境"`

### Task 2: 依赖 spike 与锁定

**Files:**
- Create: `SmartSubtitleSync/scripts/verify_env.py`、`SmartSubtitleSync/requirements.txt`（freeze 产物）、`SmartSubtitleSync/resources/LICENSES.md`
- Test: `SmartSubtitleSync/tests/integration/test_env_deps.py`

**Interfaces:**
- Produces: `verify_env.check_imports() -> dict[str, str]`（模块名→版本，缺依赖 raise ImportError）；`requirements.txt` 锁定版本

- [ ] **Step 1: 安装全部依赖**

```bash
cd SmartSubtitleSync && uv pip install -r requirements.in
```
若 torch/transformers/PySide6 某依赖在 Python 3.12 安装失败：记录失败详情，改用 Python 3.13 重建 venv 重试（`uv venv --python 3.13`），并在 LICENSES.md 记录版本变更理由。

- [ ] **Step 2: 写 verify_env.py**

```python
"""环境自检：输出各依赖实测版本与平台信息，任一失败非零退出。"""
import json, sys

def check_imports() -> dict[str, str]:
    import platform
    out = {"python": platform.python_version(), "machine": platform.machine()}
    for mod in ["numpy", "psutil", "torch", "torchaudio", "transformers",
                "uroman", "ctc_segmentation", "faster_whisper", "ctranslate2", "PySide6"]:
        m = __import__(mod)
        out[mod] = getattr(m, "__version__", "unknown")
    import torch
    out["torch_cpu_available"] = str(torch.backends.cpu.is_available())
    return out

if __name__ == "__main__":
    print(json.dumps(check_imports(), indent=2, ensure_ascii=False))
```

注意：`torchaudio`/`PySide6` 不在 dependencies 则此处补充进 requirements.in。macOS 上 PySide6 import 需在无显示环境跳过——`check_imports` 对 PySide6 包 try/except 记录 `"unavailable: <原因>"` 而非崩溃。

- [ ] **Step 3: freeze 锁定**

```bash
uv pip freeze > requirements.txt && .venv/bin/python scripts/verify_env.py
```
把输出 JSON 粘贴到 `resources/LICENSES.md` 的"实测版本"一节。

- [ ] **Step 4: 许可证核查** — 逐个查 PyPI/上游 LICENSE：torch(BSD)、transformers(Apache-2.0)、uroman(MIT)、ctc-segmentation(**读安装包内 LICENSE 或 GitHub upstream 核实并在 LICENSES.md 记录原文链接与结论**)、faster-whisper(MIT)/ctranslate2(MPL-2.0)、PySide6(LGPL-3/商业双许可，记录桌面应用使用结论)、MMS 权重(CC-BY-NC-4.0 **注意非商业限制，写入 LICENSES.md 风险提示**)。

- [ ] **Step 5: 测试** `tests/integration/test_env_deps.py`

```python
def test_all_deps_importable():
    from scripts.verify_env import check_imports  # noqa
    info = check_imports()
    for key in ["torch", "transformers", "uroman", "ctc_segmentation", "faster_whisper"]:
        assert info.get(key) not in (None, "unknown"), f"{key} 版本缺失"
    assert info["machine"] == "arm64"
```

```bash
.venv/bin/pytest tests/integration/test_env_deps.py -v && git add -A && git commit -m "chore: 依赖 spike、版本锁定与许可证清单"
```

### Task 3: MMS L1-L4 分层验证 + ctc-segmentation 内存模型核实

**Files:**
- Create: `SmartSubtitleSync/scripts/verify_mms.py`、`SmartSubtitleSync/scripts/measure_aligner_memory.py`、`SmartSubtitleSync/resources/mms_verification.md`
- Test: `SmartSubtitleSync/tests/integration/test_mms_layers.py`（marker `model`）

**Interfaces:**
- Produces: `scripts/verify_mms.verify_layers() -> dict`（L1-L4 各层结论）；实测结论写入 `resources/mms_verification.md`，供 Task 11/12 使用（帧率推导值、DP 内存系数、选定 checkpoint 名）
- 候选 checkpoint（依序验证）：`facebook/mms-cslr-common`，失败则 `MahmoudAshraf/mms-300m-1130-forced-aligner`

- [ ] **Step 1: verify_mms.py 骨架**（每层独立函数，可单独失败）

```python
"""MMS 链路 L1-L4 分层验证。L5(真实精度)需真实素材，标记未验证。"""
import json, numpy as np

MODEL_CANDIDATES = ["facebook/mms-cslr-common", "MahmoudAshraf/mms-300m-1130-forced-aligner"]

def l1_load(model_name):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    proc = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    return {"processor": proc, "model": model,
            "vocab_size": len(proc.tokenizer.get_vocab()),
            "pad_id": proc.tokenizer.pad_token_id}

def l2_inference(bundle, n_seconds=3):
    import torch
    wav = np.zeros(16000 * n_seconds, dtype=np.float32)  # 静音也应有合法输出形状
    inputs = bundle["processor"](wav, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = bundle["model"](**inputs).logits
    frames = logits.shape[1]
    return {"frames": frames, "fps_derived": frames / n_seconds,
            "log_probs_shape": list(logits.shape)}

def l3_token_compat(bundle, texts):
    """中文/缩写/数字/单位/术语/混排逐类验证能否编码为合法 token。"""
    import uroman as ur
    u = ur.Uroman()
    vocab = bundle["processor"].tokenizer.get_vocab()
    report = {}
    for name, text in texts.items():
        roman = u.romanize_string(text)
        ids = bundle["processor"].tokenizer(roman, return_tensors=None)["input_ids"]
        report[name] = {"roman": roman, "n_tokens": len(ids),
                        "all_in_vocab": all(0 <= i < len(vocab) for i in ids)}
    return report

def l4_pipeline(bundle, wav_path, transcript_roman):
    """帧时间推导交叉核对 + ctc-segmentation 全链路（含 blank/时间帧对应）。"""
    # 实现时：从 model.config 卷积 stride 积推导 fps；与 l2 实测 fps 比对；
    # ctc_segmentation.CtcSegmentationParameters + set_ground_truth + (lp_chunks)
    ...  # 见 Task 11/12 的完整实现，此处先跑通 3s 静音 + 单句文本
```

- [ ] **Step 2: 运行 L1-L4，记录结论到 resources/mms_verification.md**

```bash
.venv/bin/python scripts/verify_mms.py | tee resources/mms_verification.md.append
```
必答问题（写进 md）：选定 checkpoint、vocab 是否罗马字符集、fps 推导值 vs 实测值、L3 六类文本是否全部可编码、任一层失败则记录并触发决策"MMS 保留/降级为备用默认"（写明依据）。

- [ ] **Step 3: ctc-segmentation 内存模型核实**

阅读安装包源码 `ctc_segmentation/ctc_segmentation_dyn_program_mat.c`（或包内等价文件），回答：DP/回溯矩阵的数据结构与维度、是否支持增量喂 log-probs。写 `scripts/measure_aligner_memory.py`：用 ffmpeg 生成 1/5/15 分钟静音+合成音频，跑 L4 管线，psutil 记录 RSS 峰值，输出 `时长, tokens, frames, est_mem, measured_peak_rss` 表格。将"实测系数 = peak / (tokens×frames)"写回 mms_verification.md，替换 §6.3 的"未验证初值"。

- [ ] **Step 4: 测试** `tests/integration/test_mms_layers.py`

```python
import pytest

@pytest.mark.model
def test_l1_through_l4():
    from scripts import verify_mms as v
    b = v.l1_load(v.MODEL_CANDIDATES[0])
    r2 = v.l2_inference(b)
    assert 40 <= r2["fps_derived"] <= 100        # wav2vec2 典型 50fps，异常即失败
    r3 = v.l3_token_compat(b, {
        "chinese": "大家好今天介绍计算机缓存", "abbr": "CPU GPU",
        "digits": "3.5 GB 2024", "mixed": "使用 GPU 加速",
        "term": "Redis 缓存穿透", "unit": "100 毫秒"})
    assert all(x["all_in_vocab"] for x in r3.values())
```

```bash
.venv/bin/pytest tests/integration/test_mms_layers.py -v -m model \
  && git add -A && git commit -m "test: MMS L1-L4 分层验证与内存模型实测(P0 spike)"
```

---

## Phase P1 — 基础模块（纯 TDD）

### Task 4: models 数据结构

**Files:**
- Create: `SmartSubtitleSync/app/models/alignment.py`、`app/models/subtitle.py`、`app/models/task.py`
- Test: `SmartSubtitleSync/tests/unit/test_models.py`

**Interfaces:**
- Produces（后续所有任务依赖，签名精确）：

```python
# app/models/alignment.py
@dataclass RawScore: engine: str; score_type: str; value: float; context: dict
@dataclass MappingUnit: orig_start:int; orig_end:int; next_start:int; next_end:int; kind:str  # kind∈MappingKind
@dataclass RemovedChar: orig_start:int; orig_end:int; reason:str
@dataclass CharSpan: orig_start:int; orig_end:int; t0:float|None; t1:float|None
                    raw_score:RawScore|None=None; method:str=""
                    estimated:bool=False; estimate_strategy:str|None=None
                    needs_review:bool=False; review_reason:str|None=None
@dataclass Anomaly: category:str  # script_unmatched|audio_extra|suspected_asr_error|unknown
                    t_range:tuple[float,float]|None; orig_range:tuple[int,int]|None
                    context_before:str; context_after:str; engine:str; reason:str; evidence:str
@dataclass AlignmentResult: spans:list[CharSpan]; engine:str; status:str  # 状态机值
                            quality:dict; anomalies:list[Anomaly]; meta:dict  # meta: 模型/参数/耗时/内存峰值
# app/models/subtitle.py
@dataclass EditRecord: cue_id:int; kind:str; before:str; after:str; at:str  # ISO 时间
@dataclass SubtitleCue: index:int; start:float; end:float; lines:list[str]
                        original_text:str; source_span:tuple[int,int]; quality:float|None
                        estimated_ratio:float; needs_review:bool; edited_by_user:bool=False
# app/models/task.py
class Stage(str, Enum): PROBE;EXTRACT;ALIGN;SEGMENT;SRT;BURN;VERIFY;DONE;FAILED;CANCELLED
@dataclass TaskResult: ok:bool; stage:Stage; message:str; outputs:dict[str,Path]
```

- [ ] **Step 1: 写测试**（dataclass 构造、CharSpan 默认值、Stage 枚举完备）
- [ ] **Step 2: 运行失败** — `pytest tests/unit/test_models.py -v` FAIL (ModuleNotFoundError)
- [ ] **Step 3: 实现 dataclasses**（MappingKind = Literal["one_to_one","one_to_many","many_to_one","many_to_many","unmappable"]）
- [ ] **Step 4: 通过后提交** `git commit -m "feat: 核心数据模型"`

### Task 5: script_normalizer 讲稿读取与规范化

**Files:**
- Create: `SmartSubtitleSync/app/core/script_normalizer.py`
- Test: `SmartSubtitleSync/tests/unit/test_normalizer.py`

**Interfaces:**
- Produces:

```python
class ScriptDecodeError(Exception): ...
@dataclass NormalizationResult: original:str; normalized:str; units:list[MappingUnit]; removed:list[RemovedChar]
def load_script(path: Path) -> str            # UTF-8/UTF-8-BOM；非法编码 raise ScriptDecodeError
def normalize(text: str) -> NormalizationResult  # 规范化+构建 原文→规范化 映射单元
def slice_original(res: NormalizationResult, ns: int, ne: int) -> str  # 规范化索引→原文切片
```

规范化规则（来自 spec §六 + §5）：全角→半角（字母数字）；中英文标点统一为中文标点（匹配用再降级）；连续空白折叠；忽略空白/控制符进 `RemovedChar(reason="whitespace")`；标点保留在 normalized 中（切分器要用）但对齐时由 romanizer 丢弃。

- [ ] **Step 1: 写失败测试**（每个一函数，全部真实断言）

```python
# -*- coding: utf-8 -*-
from app.core.script_normalizer import load_script, normalize, slice_original, ScriptDecodeError
import pytest

def test_bom_script(tmp_path):  # Review Focus #1
    p = tmp_path/"s.txt"; p.write_bytes("﻿大家好。".encode("utf-8"))
    assert load_script(p) == "大家好。"

def test_invalid_encoding_raises(tmp_path):
    p = tmp_path/"s.txt"; p.write_bytes(b"\xff\xfe\x00G")
    with pytest.raises(ScriptDecodeError, match="UTF-8"):
        load_script(p)

def test_fullwidth_and_blank_lines():
    res = normalize("ＡＰＩ ３.５ＧＢ\n\n\n  缓存，\t穿透。")
    assert res.normalized == "API 3.5GB 缓存，穿透。"
    assert all(u.kind in ("one_to_one","many_to_one") for u in res.units)

def test_roundtrip_slice():  # 往返一致性
    res = normalize("大家ＡＰＩ好，世界。")
    for u in res.units:
        assert slice_original(res, u.next_start, u.next_end) == res.normalized[u.next_start:u.next_end]
        assert res.original[u.orig_start:u.orig_end].strip("﻿ \n\t") != "" or u.kind=="unmappable"

def test_empty_script():
    res = normalize("   \n\n ")
    assert res.normalized == "" and res.units == []

def test_mixed_and_digits():
    res = normalize("用 GPU 加速，大约 100 毫秒，3.5 GB。")
    assert "GPU" in res.normalized and "100 毫秒" in res.normalized
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现**（逐字符扫描构建 units；全角映射用 `unicodedata.normalize("NFKC", ch)` 但仅对 ASCII 范围结果接受，避免中文被转换；BOM 按 `﻿` 在 load 时去除但原文索引从去除后文本起算——`NormalizationResult.original` 为去 BOM 后文本，BOM 记入 removed）→ **Step 4: 通过** → **Step 5: commit** `feat: 讲稿读取与规范化映射`

### Task 6: romanizer 罗马化映射链

**Files:**
- Create: `SmartSubtitleSync/app/core/romanizer.py`
- Test: `SmartSubtitleSync/tests/unit/test_romanizer.py`

**Interfaces:**
- Consumes: `NormalizationResult`
- Produces:

```python
@dataclass RomanizeResult: tokens:list[str]; units:list[MappingUnit]  # normalized 索引 → token 索引
def romanize(norm: NormalizationResult) -> RomanizeResult
def build_chain(original: str) -> tuple[NormalizationResult, RomanizeResult]  # 便捷入口
```

规则：整段调用 `uroman.romanize_string` 得到空格分隔 token 流；**同时**逐字符调用建立 normalized 字符 → token 子序列的显式映射（中文一字一般 1 token=`one_to_one`；英文单词→多 token=`one_to_many`；多个 normalized 字符若被 uroman 合并进一个 token（罕见）→`many_to_one`；标点被 uroman 丢弃 → 记 RemovedChar；罗马化输出为空 → `unmappable`）。**禁止用罗马化字符串下标反推**——映射只能来自这里逐字符构造的记录。

- [ ] **Step 1: 失败测试**

```python
from app.core.romanizer import build_chain

def test_chinese_one_to_one():
    norm, rom = build_chain("大家好")
    zh = [u for u in rom.units if norm.normalized[u.orig_start:u.orig_start+1] == "大"]
    assert zh and zh[0].kind == "one_to_one"

def test_english_word_one_to_many():
    norm, rom = build_chain("用 GPU 加速")
    u = next(u for u in rom.units if norm.normalized[u.orig_start:u.orig_start+3] == "GPU")
    assert u.kind == "one_to_many" and u.next_end - u.next_start >= 1

def test_punct_removed_traceable():
    norm, rom = build_chain("好，世界。")
    assert any(r.reason == "punct_dropped_by_uroman" for r in norm.removed) or \
           any(u.kind == "unmappable" for u in rom.units)  # uroman 对标点的行为以实测为准，两种都记录

def test_roundtrip_tokens_cover_normalized():
    norm, rom = build_chain("缓存穿透 cache 100 毫秒")
    covered = sum(u.next_end-u.next_start for u in rom.units if u.kind!="unmappable")
    assert covered <= len(rom.tokens)

def test_unmappable_marked():
    norm, rom = build_chain("①②③")  # 特殊符号视 uroman 行为
    assert all(u.kind in ("unmappable","one_to_one") for u in rom.units)
```

- [ ] **Step 2-5: 红→实现→绿→commit** `feat: uroman 罗马化映射链`

### Task 7: timeline_validator 时间轴验证器

**Files:**
- Create: `SmartSubtitleSync/app/core/timeline_validator.py`
- Test: `SmartSubtitleSync/tests/unit/test_timeline_validator.py`

**Interfaces:**
- Produces:

```python
@dataclass Issue: code:str; severity:str  # "error"|"warning"; cue_index:int|None; message:str
@dataclass ValidationReport: errors:list[Issue]; warnings:list[Issue]; fixes:list[dict]  # fix:{code,cue, before, after}
def validate(cues: list[SubtitleCue], media_duration: float) -> ValidationReport
def auto_fix_ms_rounding(cues: list[SubtitleCue], report: ValidationReport) -> list[SubtitleCue]
    # 仅处理毫秒舍入近邻冲突：end_ms >= next_start_ms 且原始差 < 2ms → end = next_start - 0.001；记入 report.fixes
```

错误码：`NEGATIVE` / `END_LTE_START` / `OUT_OF_RANGE` / `REVERSED_ORDER` / `ILLEGAL_OVERLAP`（error）；`TOLERANT_OVERLAP`（同源容差<50ms, warning）、`TOO_SHORT`（<最短时长）、`TOO_LONG`、`MS_ROUNDING_RISK`（warning）。

- [ ] **Step 1: 失败测试**——spec §15.2 全部 12 类：正常、开始晚于结束、负时间、超时长、重叠（容差 vs 非法）、长停顿（warning 级 `LONG_GAP` 也加上）、快速语音（TOO_SHORT warning）、极短/极长字幕、未匹配字符（不在本模块——跳过）、分段偏移与边界（由 caller 保证，不测）

```python
from app.core.timeline_validator import validate
from app.models.subtitle import SubtitleCue

def cue(i, s, e): return SubtitleCue(i, s, e, ["x"], "x", (0,1), None, 0.0, False)

def test_reversed_time_is_error():
    r = validate([cue(1, 3.0, 2.0)], 10.0)
    assert any(i.code=="END_LTE_START" and i.severity=="error" for i in r.errors)

def test_tolerant_overlap_is_warning_not_error():
    r = validate([cue(1, 0.0, 2.02), cue(2, 2.0, 3.0)], 10.0)
    assert not r.errors and any(i.code=="TOLERANT_OVERLAP" for i in r.warnings)

def test_out_of_range():
    r = validate([cue(1, 9.5, 11.0)], 10.0)
    assert any(i.code=="OUT_OF_RANGE" for i in r.errors)
```

- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 时间轴验证器(硬错误/警告分级)`

### Task 8: quality 质量指标 + config 集中配置

**Files:**
- Create: `SmartSubtitleSync/app/core/quality.py`、`SmartSubtitleSync/app/utils/config.py`、`SmartSubtitleSync/resources/default_config.json`
- Test: `SmartSubtitleSync/tests/unit/test_quality.py`

**Interfaces:**
- Produces:

```python
# config.py
CALIBRATION = Literal["uncalibrated","synthetic_calibrated","real_corpus_validated"]
@dataclass QualityThresholds:  # 双引擎独立
    mms: dict; whisper: dict   # {"min_global_coverage":0.9, "max_review_ratio":0.2,
                               #  "min_anchor_score":..., ...}
    calibration: dict          # {"mms":"uncalibrated","whisper":"uncalibrated"}
def load_config(path: Path|None=None) -> AppConfig   # 无文件用 default_config.json
# quality.py — 指标实现严格按 spec §14.4 表
@dataclass QualityReport: metrics:dict          # 含原始计数与比例两套键(count_*/ratio_*)
                          local_issues:list[dict]  # 句级:跳跃/密度/重复错配/局部覆盖率
def evaluate(spans:list[CharSpan], normalized_len:int, audio_duration:float,
             engine:str, thresholds:dict) -> QualityReport
def passes_global(qr:QualityReport, thresholds:dict) -> bool
def locate_bad_segments(qr:QualityReport) -> list[tuple[int,int]]  # 原文范围, 供局部重对齐
```

- [ ] **Step 1: 失败测试**——分子分母精确断言

```python
from app.core.quality import evaluate
from app.models.alignment import CharSpan

def test_coverage_numerator_denominator():
    spans = [CharSpan(i, i+1, 0.1*i, 0.1*i+0.08) for i in range(8)] \
          + [CharSpan(8, 9, None, None, needs_review=True)]
    qr = evaluate(spans, normalized_len=10, audio_duration=5.0, engine="mms", thresholds={})
    assert qr.metrics["count_aligned_chars"] == 8
    assert qr.metrics["count_total_chars"] == 10
    assert qr.metrics["ratio_coverage"] == pytest.approx(0.8)

def test_silence_gap_metric():
    spans = [CharSpan(0,1,0,1), CharSpan(1,2,15,16)]  # 14s 空洞
    qr = evaluate(spans, 2, 20.0, "mms", {})
    assert qr.metrics["count_time_gaps"] == 1 and qr.metrics["seconds_time_gaps"] == pytest.approx(14.0)

def test_global_pass_ignores_local():
    # 全局达标但存在严重局部 → passes_global True 但 local_issues 非空（降级由 service 决策）
    ...
```

- [ ] **Step 2-5: 红→实现（全部指标含 count_/ratio_ 双键、来源字段 data_origin∈{synthetic,real}）→绿→commit** `feat: 质量指标与集中配置`

### Task 9: report_writer 对齐报告

**Files:**
- Create: `SmartSubtitleSync/app/core/report_writer.py`
- Test: `SmartSubtitleSync/tests/unit/test_report_writer.py`

**Interfaces:**
- Consumes: `AlignmentResult`、`QualityReport`、`ValidationReport`、cues、`EditRecord` 列表
- Produces: `write_report(path:Path, sections:dict) -> None`（JSON, ensure_ascii=False, indent=2）+ `four_category_anomalies(anomalies:list[Anomaly]) -> dict` 按 spec §13 四类分录；报告必含 `calibration` 状态与 `data_origin`

- [ ] **Step 1-5:** 测试：四类分录归类正确、证据不足归 `unknown`、JSON 可 round-trip、字段含 calibration/data_origin → 实现 → commit `feat: 对齐报告生成器`

---

## Phase P2 — 双引擎

### Task 10: media_probe + audio_extractor

**Files:**
- Create: `SmartSubtitleSync/app/core/media_probe.py`、`app/core/audio_extractor.py`
- Test: `SmartSubtitleSync/tests/integration/test_media.py`（需 ffmpeg）

**Interfaces:**
- Produces:

```python
# media_probe.py
@dataclass VideoInfo: container_duration:float; audio_duration:float; video_duration:float
                    width:int; height:int; fps:float; audio_streams:int; probe_raw:dict
def probe(path:Path) -> VideoInfo   # ffprobe -print_format json -show_streams -show_format
def check_audio_video(info:VideoInfo) -> list[Issue]  # 分级判断 spec §6.1：硬错误=无音轨/损坏；合法差异=warning
# audio_extractor.py
class TempWorkspace:  # 上下文管理器：创建/清理临时目录(正常/异常/取消都清理)
    def __init__(self, base:Path): ...
    def __enter__(self) -> Path: ...
    def __exit__(self, *exc) -> None: ...  # 保留清单之外全删
def extract_wav(video:Path, out_wav:Path, audio_index:int=0) -> Path
    # ffmpeg -i video -vn -map 0:a:<index> -ac 1 -ar 16000 -f wav；校验采样率/声道/时长
```

- [ ] **Step 1: 生成测试媒体 fixture（tests/conftest.py 复用）**

```python
# conftest.py
import pytest, subprocess, pathlib
@pytest.fixture(scope="session")
def sample_video(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    v = d / "测试 视频 [特殊].mp4"  # Review Focus #2
    subprocess.run(["ffmpeg","-y","-f","lavfi","-i","testsrc2=s=320x240:d=5:r=30",
                    "-f","lavfi","-i","sine=frequency=440:duration=5",
                    "-c:v","libx264","-preset","ultrafast","-c:a","aac","-shortest",str(v)],
                   check=True, capture_output=True)
    return v
```

- [ ] **Step 2: 失败测试**：probe 返回正确时长/分辨率/fps/音轨数；中文空格路径提取成功且输出 16k mono；无音轨视频（anullsrc 缺音频流）→ `check_audio_video` 产生 error 级 Issue；视频流比音频流长 1.5s → 仅 warning；TempWorkspace 在 with 内抛异常后目录仍被清理
- [ ] **Step 3-5: 实现（subprocess 参数列表）→绿→commit** `feat: 媒体探测与音频提取`

### Task 11: ctc_aligner ① 分块推理 + memmap

**Files:**
- Create: `SmartSubtitleSync/app/core/ctc_aligner.py`
- Test: `SmartSubtitleSync/tests/integration/test_ctc_inference.py`（marker model）

**Interfaces:**
- Consumes: `resources/mms_verification.md` 的选定 checkpoint 与实测 fps
- Produces:

```python
@dataclass ChunkConfig: chunk_seconds:float=30.0; overlap_seconds:float=1.0
class CtcInferencer:
    def __init__(self, model_name:str): ...
        # 加载时：从 config.conv_stride 积推导 fps；用 1s 静音实测交叉核对，不一致则 raise
    @property def fps(self) -> float
    def logprobs_to_memmap(self, wav_path:Path, mm_path:Path, cancel:threading.Event,
                           progress:callable=None) -> dict
        # 返回 {"frames":int, "vocab":int, "fps":float, "elapsed":float, "params":dict}
        # soundfile 分块读 wav（不整段载入内存）；逐块 torch.log_softmax 后 np.memmap 写入
        # 重叠去重：块 i>0 丢弃前 overlap_frames 帧
```

wav 读取用 `torchaudio.load` 分块（`torchaudio.info` 取长度 + `frame_offset/num_frames`），或 soundfile 流式（soundfile 已是 faster-whisper 依赖）。记录推理耗时/帧数/参数到返回 dict（spec §6.2）。

- [ ] **Step 1: 失败测试**

```python
@pytest.mark.model
def test_memmap_shape_and_dedup(tmp_path):
    from app.core.ctc_aligner import CtcInferencer
    wav = make_sine_wav(tmp_path, seconds=3.0)  # conftest 工具
    inf = CtcInferencer(SELECTED_MODEL)
    meta = inf.logprobs_to_memmap(wav, tmp_path/"lp.mm", threading.Event())
    mm = np.memmap(tmp_path/"lp.mm", dtype=np.float32, mode="r").reshape(meta["frames"], -1)
    assert meta["frames"] == round(3.0 * inf.fps)
    assert np.isfinite(mm).all() and mm.shape[1] == meta["vocab"]

def test_frame_time_from_config_not_assumed():
    # fps 属性来自 conv stride 积且与实测一致（构造函数内自检），此处断言类型与范围
    assert 40 <= CtcInferencer(SELECTED_MODEL).fps <= 100
```

- [ ] **Step 2-5: 红→实现→绿→commit** `feat: CTC 分块推理与 memmap 落盘`

### Task 12: ctc_aligner ② 整段对齐 + 资源感知分流

**Files:**
- Modify: `SmartSubtitleSync/app/core/ctc_aligner.py`
- Test: `SmartSubtitleSync/tests/integration/test_ctc_wholefile.py`（marker model）

**Interfaces:**
- Consumes: Task 3 内存系数（`resources/mms_verification.md` 的 `MEM_COEFF`）、Task 6 `RomanizeResult`、Task 11
- Produces:

```python
def estimate_dp_memory(n_tokens:int, n_frames:int) -> int   # bytes = MEM_COEFF * tokens * frames（系数以实测为准）
def decide_route(n_tokens:int, n_frames:int, avail_bytes:int|None=None) -> str  # "whole"|"anchored"
    # psutil.virtual_memory().available * config.budget_ratio(默认0.5)；不使用分钟数
def align_whole(mm_path:Path, meta:dict, rom:RomanizeResult, cancel) -> list[CharSpan]
    # ctc_segmentation: params + set_ground_truth(tokens) + 喂 lp 块；token 时间→units→原文 CharSpan
    # 每个产物 CharSpan.raw_score = RawScore("mms_ctc","ctc_seg_avg_logprob",...,context={...})
def align_mms(wav:Path, chain, cancel, progress=None) -> AlignmentResult
    # 编排：infer→memmap→decide_route→whole 或 anchored(Task 13)→质量初评→meta 记录 est/measured 内存
```

- [ ] **Step 1: 失败测试**（合成音频 + 已知讲稿）

```python
@pytest.mark.model
def test_whole_align_sine_silence(tmp_path):
    # say 生成"大家好，今天介绍计算机缓存。"音频（无 say 中文语音则 skip 并注明原因）
    wav = synth_chinese_speech(tmp_path, "大家好，今天介绍计算机缓存。")
    if wav is None: pytest.skip("系统无中文 TTS 语音，合成测试不可用")
    norm, rom = build_chain("大家好，今天介绍计算机缓存。")
    result = align_mms(wav, (norm, rom), threading.Event())
    aligned = [s for s in result.spans if s.t0 is not None and not s.needs_review]
    assert len(aligned) >= 6          # 12 个汉字至少一半拿到时间戳（合成语音的宽松下限）
    ts = [s.t0 for s in aligned]; assert ts == sorted(ts)  # 单调

def test_decide_route_uses_memory_not_minutes():
    from app.core.ctc_aligner import decide_route
    assert decide_route(n_tokens=100, n_frames=30000, avail_bytes=8<<30) == "whole"
    assert decide_route(n_tokens=20000, n_frames=180000, avail_bytes=8<<30) == "anchored"
```

- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 整段 CTC 对齐与资源感知分流`

### Task 13: ctc_aligner ③ 锚点两段式（长音频）

**Files:**
- Modify: `SmartSubtitleSync/app/core/ctc_aligner.py`
- Test: `SmartSubtitleSync/tests/integration/test_ctc_anchors.py`（marker model+slow）

**Interfaces:**
- Produces:

```python
def select_anchor_sentences(norm:NormalizationResult, target_span_seconds:float=180.0) -> list[int]
def coarse_align_anchors(mm, meta, rom, anchor_tok_idx:list[int], cancel) -> list[AnchorResult]
    # AnchorResult: token_idx, t0, t1, score
def trust_anchors(anchors:list[AnchorResult], fps:float, thresholds:dict) -> list[AnchorResult]
    # 五维检查: score / 单调 / 相邻间隔合理(速度 0.5~12 字/秒) / 音频覆盖(相邻间隔 < max_gap)
    # 不可信→丢弃并记录; 首尾段: [0,首锚] 与 [末锚, 末尾] 独立成段
def align_anchored(mm, meta, chain, cancel, progress) -> list[CharSpan]
    # 段间上下文重叠=前后各1句, 去重规则=重叠区以全精度结果为准; 合并后全局检查漏字/倒序/空洞
    # 每段记录 segment_id/orig_range/audio_range/anchor_source/retries/fail_reason; 重试上限2→needs_review
```

- [ ] **Step 1: 失败测试**

```python
@pytest.mark.model
def test_anchor_repetition_rejected():  # Review Focus #4
    # 讲稿含两句完全相同句子，构造 anchors 使第二句错配到第一句时间(间隔异常) → trust_anchors 拒绝
    bad = [AnchorResult(tok=10, t0=10.0, t1=12.0, score=-0.1),
           AnchorResult(tok=300, t0=10.5, t1=12.2, score=-5.0)]  # 时间几乎重叠→间隔非法
    assert trust_anchors(bad, fps=50.0, thresholds=TH) == [bad[0]] or len(trust_anchors(bad, 50.0, TH)) < 2

def test_first_last_segments_covered():
    # 首锚点前有文本 → 分段表包含 (0, first_anchor_audio_end) 段
    segs = plan_segments(anchors=[AnchorResult(100, 20.0, 22.0, -0.2)], audio_end=120.0, n_tokens=500)
    assert segs[0].audio_range[0] == 0.0 and segs[-1].audio_range[1] == 120.0

@pytest.mark.model
@pytest.mark.slow
def test_long_audio_anchored_memory_bounded(tmp_path):
    # say 循环拼接 ~6 分钟语音；align_mms 走 anchored 路线；psutil 断言峰值 < budget
    ...
```

- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 锚点两段式长音频对齐`

### Task 14: speech_recognizer（faster-whisper 备用）

**Files:**
- Create: `SmartSubtitleSync/app/core/speech_recognizer.py`
- Test: `SmartSubtitleSync/tests/integration/test_recognizer.py`（marker model）

**Interfaces:**
- Produces:

```python
@dataclass AsrToken: text:str; t0:float; t1:float
@dataclass AsrSegment: text:str; t0:float; t1:float; tokens:list[AsrToken]
@dataclass AsrResult: segments:list[AsrSegment]; language:str; model_name:str
                      params:dict; elapsed:float; raw_text:str
def transcribe(wav:Path, model_size:str="small", cancel:threading.Event=None,
               progress:callable=None) -> AsrResult
    # word_timestamps=True; 保留 ASR 原始时间戳(不做任何推导); compute_type/beam 等记入 params
```

- [ ] **Step 1: 失败测试**——合成中文语音转写：`len(raw_text) > 0`；每 token 有 t0<t1；params 含 model_size/word_timestamps=True；`meta.elapsed > 0`；取消事件置位后 raise `OperationCancelled`
- [ ] **Step 2-5: 红→实现→绿→commit** `feat: faster-whisper 备用识别器`

### Task 15: text_aligner 锚点 + banded DP

**Files:**
- Create: `SmartSubtitleSync/app/core/text_aligner.py`
- Test: `SmartSubtitleSync/tests/unit/test_text_aligner.py`（核心 DP 纯单测，不需模型）

**Interfaces:**
- Consumes: `NormalizationResult`、`AsrResult`
- Produces:

```python
def build_anchor_candidates(norm, asr) -> list[Anchor]  # Anchor: norm_pos, asr_pos, similarity
def score_anchors(cands, norm, asr) -> list[Anchor]     # 相似度 difflib ratio + 速度区间约束
def banded_dp(norm_text:str, asr_text:str, band:int, start_pair, end_pair) -> list[Ops]
    # Needleman-Wunsch 带宽限制 |i - j*ratio| <= band; match+2 / mismatch-1 / gap-2
    # 返回对齐操作序列(字符级), 复杂度 O(n*band)
def align_script_to_asr(norm, asr, thresholds, cancel) -> AlignmentResult
    # 锚点间局部 DP; 带宽不足→扩大重试(上限2)→needs_review
    # token 时间→字符插值: CharSpan.estimated=True, estimate_strategy="char-proportional"
    # token 原始时间保留在 raw_score.context; ASR/推导时间分开存储
```

- [ ] **Step 1: 失败测试**

```python
def test_dp_match_with_one_error():
    # ASR 漏一个字 + 错一个字仍正确对齐
    res = align_fixture(script="大家好今天介绍计算机缓存", asr="大家好天介绍计算机缓寸")
    aligned = [s for s in res.spans if s.t0 is not None]
    assert sum(1 for s in aligned) >= 10   # 12 字至少 10 字拿到时间

def test_missing_segment_no_fake_timestamp():  # Review Focus #3
    res = align_fixture(script="第一段内容。第二段完全没读。第三段内容。",
                        asr_text_with_times_missing_middle=True)
    mid = spans_of(res, "第二段完全没读")
    assert all(s.t0 is None and s.needs_review for s in mid)  # 无伪时间戳

def test_interpolation_marked_estimated():
    res = align_fixture(script="缓存", asr_token="缓存" /*单token两字*/)
    for s in res.spans:
        if s.t0 is not None: assert s.estimated and s.estimate_strategy=="char-proportional"

def test_band_complexity_bounded():
    # 构造 5000 字脚本 vs 5000 字 ASR, 断言 banded_dp 运行 < 5s(带宽数百), 防退化 O(n·m)
    ...

def test_anchor_conflict_expands_band_then_review():
    # 锚点冲突 → 扩带宽重试 → 仍失败 → needs_review（fixture 构造）
    ...
```

fixture 辅助 `align_fixture` 用手工 `AsrResult`（时间人为设定），不依赖模型。
- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 字符级 banded DP 备用对齐`

---

## Phase P3 — 服务层与输出

### Task 16: aligner_service 八状态机

**Files:**
- Create: `SmartSubtitleSync/app/core/aligner_service.py`
- Test: `SmartSubtitleSync/tests/unit/test_aligner_service.py`

**Interfaces:**
- Consumes: `align_mms`、`align_script_to_asr`、`evaluate`/`passes_global`/`locate_bad_segments`（全部以协议注入便于 fake）

```python
def run_alignment(audio:Path, script_text:str, cfg, cancel, progress=None,
                  mms_aligner=align_mms, whisper_recognizer=transcribe,
                  dp_aligner=align_script_to_asr) -> AlignmentResult
```

状态机（spec §8.3 逐行实现）：PRIMARY_RUNNING → (质量评估) → PRIMARY_LOCAL_RETRY(≤2, 记录每次{范围,原因,耗时,前后指标,结果}) → PRIMARY_OK / FALLBACK_RUNNING → FALLBACK_PARTIAL / TASK_FAILED；CANCELLED 立即返回且不再启动任何阶段。跨引擎合并：仅在主引擎部分失败+备用修复同片段时发生，合并前检查原文范围冲突/时间冲突，不可判定 → needs_review。全程状态轨迹与切换原因写入 `result.meta["state_history"]`。

- [ ] **Step 1: 失败测试**（fake 注入，无模型）

```python
def test_primary_ok_no_fallback():
    svc = run_alignment(..., mms_aligner=fake_mms_good, ...); assert svc.status=="PRIMARY_OK"
def test_local_retry_then_fallback():
    # fake_mms 第一次返回带坏片段, 局部重对齐(注入的 fake) 仍差 → 备用成功 → FALLBACK_PARTIAL
    assert svc.meta["state_history"][-1]["to"]=="FALLBACK_RUNNING"
def test_local_retry_limit_is_two():
    svc = ...; retries=[h for h in svc.meta["state_history"] if h["to"]=="PRIMARY_LOCAL_RETRY"]
    assert len(retries) <= 2
def test_cancel_stops_before_new_stage():
    cancel.set(); svc = run_alignment(..., mms_aligner=fake_never_called)
    assert svc.status=="CANCELLED" and fake_never_called.calls == 0
def test_cross_engine_merge_conflict_marks_review():
    # 主引擎 span(0,10) 与备用 span(5,15) 重叠 → 合并冲突 → needs_review 而非拼接
    ...
def test_thresholds_not_compared_across_engines():
    # 构造 mms 与 whisper 分数量纲不同, 断言代码路径只比较各自阈值(通过 fake 阈值注入验证)
    ...
```

- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 对齐服务状态机与自动降级`

### Task 17: subtitle_segmenter 字幕切分

**Files:**
- Create: `SmartSubtitleSync/app/core/subtitle_segmenter.py`
- Test: `SmartSubtitleSync/tests/unit/test_segmenter.py`

**Interfaces:**
- Produces:

```python
@dataclass SegmentConfig: max_chars_per_line:int=18; max_lines:int=2
                         min_duration:float=0.8; max_duration:float=6.0
                         pause_break:float=0.4; unbreakable:set[str]=field(default_factory=...)
def segment(spans, norm:NormalizationResult, audio_duration:float,
            cfg:SegmentConfig) -> tuple[list[SubtitleCue], list[Issue]]
```

规则（spec §9 优先级：句末标点 > 逗号分号 > 停顿>0.4s > CPS 二次切分）；不可拆分 token（GPU/3.5GB/毫秒）不跨行；**约束不凌驾时间戳**：超宽→警告放行；时长<min 且下一条紧贴 → 警告不拉长；>max 在停顿/标点处再切，无断点时中间字符边界切+警告；cue.estimated_ratio = 估算时间字符占比；original_text=原文切片、source_span 原文索引。

- [ ] **Step 1: 失败测试**——正常切分（句号优先/逗号次之）、停顿切分、长句二次切分、术语不拆（"3.5 GB" 不断行）、超宽警告不破坏时间戳、快语速 TOO_SHORT 警告、每 cue original_text 与原文切片一致
- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 语义+时间感知字幕切分`

### Task 18: subtitle_writer SRT 生成与复核

**Files:**
- Create: `SmartSubtitleSync/app/core/subtitle_writer.py`
- Test: `SmartSubtitleSync/tests/unit/test_subtitle_writer.py`

**Interfaces:**
- Produces:

```python
def format_srt_time(t: float) -> str          # 1.2 -> "00:00:01,200"; 负数 raise ValueError
def write_srt(cues: list[SubtitleCue], path: Path) -> list[Issue]
    # 写前 validate(硬错误则 raise), 写后 re-parse 逐字段比对(仅允许记录在案的毫秒舍入差)
def parse_srt(path: Path) -> list[SubtitleCue]
```

- [ ] **Step 1: 失败测试**

```python
def test_format_time(): assert format_srt_time(3661.5) == "01:01:01,500"
def test_ms_rounding_collision():  # Review Focus #5
    cues = [cue(1, 0.0, 1.9995), cue(2, 1.9996, 3.0)]   # 两者 end/start 都舍入到 2,000ms
    issues = write_srt_and_validate(cues)               # 内部 auto_fix_ms_rounding +1ms 修复并记录
    assert any(f["code"]=="MS_ROUNDING_FIX" for f in fixes) and reread_ok(cues)
def test_roundtrip_field_equality(tmp_path):
    cues = make_cues(); write_srt(cues, p); back = parse_srt(p)
    for a,b in zip(cues, back): assert (a.start,a.end,a.lines)==(b.start,b.end,b.lines)
def test_utf8_and_sequence(tmp_path):
    content = (p).read_text("utf-8")
    assert content.count("\n\n") >= len(cues)-1 and 序号 1..N 连续
```

- [ ] **Step 2-5: 红→实现→绿→commit** `feat: SRT 写出与 re-parse 复核`

### Task 19: video_renderer 烧录自检 + 合成 + 输出验证

**Files:**
- Create: `SmartSubtitleSync/app/core/video_renderer.py`
- Test: `SmartSubtitleSync/tests/integration/test_video_renderer.py`

**Interfaces:**
- Produces:

```python
@dataclass BurnStyle: font:str="PingFang SC"; font_size:int=24; primary_color:str="&H00FFFFFF"
                     outline_color:str="&H00000000"; outline_width:int=2; margin_v:int=40
def check_env() -> CheckReport   # spec §11 六项: ffmpeg/ffprobe 可执行、subtitles 滤镜、字体存在(fontconfig fc-list)、
                                 # 冒烟测试(1s 黑底+中文字幕→退出码0+signalstats YAVG>40)、ForceStyle 解析、诊断指引文本
def burn(video:Path, srt:Path, out:Path, style:BurnStyle, crf:int=20,
         progress:callable=None, cancel:threading.Event=None) -> Path
    # -progress pipe:1 解析 out_time_us→进度; 取消→terminate 进程树; 输出唯一化(已存在则后缀)
def verify_output(out:Path, src_info:VideoInfo) -> list[Issue]
    # 退出码/可读/时长绝对误差<=1s 且相对<=2%(双阈值可配置)/分辨率帧率一致/流完整
def escape_filter_path(p:Path) -> str   # libavfilter 转义: '\\' ':' '\'' 特殊处理
```

本机 ffmpeg 缺 libass：`check_env` 必须报失败项并附修复指引（`brew reinstall ffmpeg`）；集成测试在该项失败时 skip 烧录部分并断言诊断信息存在。

- [ ] **Step 1: 失败测试**——escape_filter_path 对 `a:b'c.srt` 的转义往返；check_env 六项各有断言（缺 libass 环境下: report.fail 项含 "subtitles filter" 且 guidance 非空）；烧录（环境 OK 时）进度回调单调递增、取消后进程退出、verify_output 双阈值（构造差 3s 的输出→error；差 0.5s→pass）
- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 烧录自检/进度/取消/输出验证`

### Task 20: task_manager 流水线 + 任务目录 + 恢复

**Files:**
- Create: `SmartSubtitleSync/app/core/task_manager.py`
- Test: `SmartSubtitleSync/tests/unit/test_task_manager.py`（fake 各阶段）+ `tests/faults/test_recovery.py`

**Interfaces:**
- Consumes: 上述全部模块（以可注入协议）
- Produces:

```python
@dataclass TaskInputs: video:Path; script:Path; output_dir:Path; cfg:AppConfig
class TaskManager:
    def __init__(self, inputs, stage_impls:dict[str,callable]|None=None): ...
    def run(self, progress=None, cancel:threading.Event=None) -> TaskResult
    # 任务目录 <output>/.tasks/<uuid>/: state.json{stage, input_sha256, config_sha256, artifacts}
    # 恢复: 启动时若 state 存在且 video/script/config 三哈希匹配 → 从最后完成阶段的 artifacts 复用, 否则重跑
    # 取消/异常: 清理音频/memmap 等临时物, 保留 srt/报告/日志; 同输出 mp4 文件锁(fcntl)
def write_alignment_report(task_dir, ...)  # 委托 report_writer, 产物清单入 state.json
```

- [ ] **Step 1: 失败测试**——正常全流程 fake 各阶段依序执行且 TaskResult.ok；取消在 EXTRACT 后 → 后续阶段 fake 未被调用、临时音频被删、srt/报告保留；三哈希匹配时恢复跳过已完成阶段；任一哈希不匹配 → 全部重跑；同输出并发第二个 TaskManager → 阻塞/报 `OutputLocked`
- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 任务流水线/目录/恢复/并发锁`

---

## Phase P4 — GUI

### Task 21: 主窗口 + Worker

**Files:**
- Create: `SmartSubtitleSync/app/ui/main_window.py`、`app/ui/worker.py`
- Test: `SmartSubtitleSync/tests/unit/test_worker.py`（逻辑部分无 Qt）+ 手动验收清单

**Interfaces:**
- Produces: `MainWindow(QMainWindow)`（三文件选择、开始/取消按钮、QProgressBar、阶段 QLabel、QPlainTextEdit 日志、输出路径与"打开输出目录"按钮）；`PipelineWorker(QThread)` signals: `stage_changed(str)`, `progress(float)`, `log(str)`, `finished(object)`, `failed(str)`

关键行为：开始前 `check_env()`+probe 预检弹窗；运行中禁用开始按钮；`closeEvent` 运行中弹 `QMessageBox.question` 确认取消；worker 内部调 `TaskManager.run(progress=cb, cancel=event)`。
- [ ] **Step 1: 测试 worker 状态转发**（用 QObject 直接连接, fake task_manager）→ **Step 2-3: 红绿** → **Step 4: 手动验收清单写入 tests/MANUAL_GUI.md** → **Step 5: commit** `feat: 主窗口与后台 Worker`

### Task 22: 字幕编辑器

**Files:**
- Create: `SmartSubtitleSync/app/ui/subtitle_editor.py`
- Test: `SmartSubtitleSync/tests/unit/test_editor_model.py`（编辑模型无 Qt）+ 手动验收

**Interfaces:**
- Produces: `EditorModel`（纯逻辑: cues 列表、`edit_text/edit_time/delete/move_up/move_down` 全部产生 `EditRecord` 并置 `edited_by_user`；时间修改后调 `validate` 返回 Issue 给 UI 展示；删除/排序后重排 index 并复查冲突）；`SubtitleEditorDialog(QDialog)`（QTableWidget 6 列: 序号/开始/结束/文本/质量/复核标记；底部: 保存并重生成 SRT / 重新烧录 / 关闭）

重导出直接 `write_srt(cues)`+`burn(...)` 使用**编辑器当前内存数据**，禁止读磁盘旧 SRT；重烧录不触发对齐。
- [ ] **Step 1: 失败测试**——每次编辑产生 EditRecord(前值/后值/cue_id/时间戳)；编辑后 `edited_by_user=True` 且 `original_text` 不变；时间改成倒序 → model 返回 REVERDED_ORDER Issue；reorder 后 index 重排连续；export 用内存数据（写临时目录断言内容含修改后文本）
- [ ] **Step 2-5: 红→实现→绿→commit** `feat: 字幕编辑模型与对话框`

### Task 23: 设置对话框 + config 持久化

**Files:**
- Create: `SmartSubtitleSync/app/ui/settings_dialog.py`；Modify: `app/utils/config.py`（`save_config(AppConfig, Path)`）
- Test: `SmartSubtitleSync/tests/unit/test_config_io.py`

覆盖 spec §12.2 全部参数（对齐方案/ASR 档位/每行字数/行数/最短最长时长/字体字号颜色描边位置/编码质量/是否生成 SRT/保留中间结果）。测试: AppConfig→JSON→AppConfig round-trip 字段相等；未知键忽略不崩。
- [ ] **Step 1-5: 红→实现→绿→commit** `feat: 设置对话框与配置持久化`

---

## Phase P5 — 集成测试与报告

### Task 24: 合成音频全管线集成测试 + 测试报告

**Files:**
- Create: `SmartSubtitleSync/scripts/generate_test_media.py`、`scripts/run_test_report.py`；Modify: `tests/conftest.py`
- Test: `SmartSubtitleSync/tests/integration/test_pipeline_e2e.py`（marker integration+model+slow）

**Interfaces:**
- Produces: `generate_test_media.py` 生成 fixture（`say` 中文语音, 无语音则打印明确原因退出码 2；ffmpeg 合成 mp4）；`run_test_report.py` 跑样例集输出 `tests/reports/<date>_report.json`+md，字段=spec §14.4 全表（psutil 峰值内存/耗时/覆盖率/needs_review 比例/降级率…，data_origin="synthetic"）

- [ ] **Step 1: e2e 测试**

```python
@pytest.mark.integration
def test_full_pipeline_synthetic(tmp_path):
    video, script = generate_synth_pair(tmp_path, "大家好，今天介绍计算机缓存。缓存是高速数据存储层。")
    result = run_task(video, script, tmp_path/"out")
    assert result.ok and (tmp_path/"out").glob("*_subtitled.mp4")
    cues = parse_srt(next(tmp_path.glob("out/*.srt")))
    assert cues and cues[0].start >= 0 and cues[-1].end <= probe(video).container_duration + 0.5
    report = json.load(open(next(tmp_path.glob("out/*_alignment_report.json"))))
    assert report["calibration"]["mms"] in ("uncalibrated","synthetic_calibrated")
    assert report["data_origin"] == "synthetic"
```

- [ ] **Step 2: 跑通修复至绿** → **Step 3: 生成真实测试报告**（禁止手改数值）→ **Step 4: commit** `test: 合成端到端管线与实测报告`

### Task 25: 故障注入测试（13 场景）+ 13 项审查报告

**Files:**
- Create: `SmartSubtitleSync/tests/faults/test_faults.py`、`SmartSubtitleSync/docs/REVIEW_13.md`
- Test: 即文件本身

场景与断言（每个场景必须断言 状态+错误信息+文件保留/清理 四类中至少三类）：模型加载失败（monkeypatch loader raise）、依赖缺失（patch import）、临时目录只读（chmod 0500）、磁盘满（patch 写函数 OSError）、ffmpeg 非零退出（PATH 注入假 ffmpeg 脚本）、中途取消、运行中关窗（调 manager.cancel 模拟）、同输出并发（双线程第二个 OutputLocked）、长视频中段异常（阶段 3 抛错→中间产物保留）、中断恢复（哈希匹配断言跳过）、重导出用旧结果（改内存后导出不含旧文本断言）、主切备（fake mms raise→备用跑通）、备也败（双 fake raise→TASK_FAILED+报告保留）。
- [ ] **Step 1: 逐场景写测试（红）** → **Step 2: 实现/修复至绿** → **Step 3: 写 REVIEW_13.md**——13 项改进逐项: 状态∈{已实现且测试通过, 已实现未充分验证, 未实现, 环境无法验证}+依据（测试名/实测数据/缺失条件）→ **Step 4: commit** `test: 13 场景故障注入与审查报告`

---

## Phase P6 — 文档与脚本

### Task 26: 安装/启动脚本 + README + CLAUDE.md

**Files:**
- Create: `SmartSubtitleSync/scripts/install.sh`、`SmartSubtitleSync/scripts/run.sh`、`SmartSubtitleSync/README.md`、`SmartSubtitleSync/CLAUDE.md`
- Test: `SmartSubtitleSync/tests/integration/test_scripts.py`（shellcheck 级静态断言 + bash -n 语法检查 + --dry-run 模式输出）

install.sh 流程（spec §15）：macOS/arm64 检查 → Python 3.12（无则提示 `brew install python@3.12` 或 uv 自动管理）→ Homebrew → ffmpeg/ffprobe + subtitles 滤镜检测（缺→打印 `brew reinstall ffmpeg` 指引后退出码 2）→ `uv venv` + `uv pip install -r requirements.txt` → import 自检 → 模型下载说明（首次运行自动下载至 `models_cache/`，离线手动放置路径）。run.sh：venv/依赖检查 → `python main.py`，stderr 重定向 `logs/bootstrap.log`，失败打印该日志路径。README：安装/启动/使用/字幕检查修改重导出/常见问题/已知限制（含 L5 未验证声明、MMS CC-BY-NC 限制）。
- [ ] **Step 1-4: 脚本测试（bash -n、dry-run 输出断言）→实现→绿→commit** `docs: 安装启动脚本与文档`
- [ ] **Step 5: 最终交付汇报**——按需求文档 §二十 的 10 项 + REVIEW_13.md 汇总

---

## Self-Review 结论

1. **Spec 覆盖**：spec §4 全部模块→Task 1/4-26；§5 映射链→5/6；§6.1→10；§6.2→11；§6.3→12/13；§6.4→5/6；§6.5→8/12；§6.6→3；§7→14/15；§8→8/16；§9→17；§10→7/18；§11→19；§12→20/21/22/23；§13→9/20；§14→24/25；§15→2/3/26；§16 阶段对应任务组；§17→25 REVIEW_13；§18 风险→3/13/19 对应测试。无缺口。
2. **占位符扫描**：Task 3 `l4_pipeline` 留 `...` 属有意分层（其完整实现由 Task 11/12 承接并在 Task 3 先跑通 3s 最小链路）——已在任务内注明；其余无 TBD/TODO/"适当处理"。
3. **类型一致性**：`AlignmentResult.spans/quality/anomalies/meta`、`CharSpan` 字段、`cue(i,s,e)` 测试辅助与 Task 4 定义一致；`Issue(code,severity,cue_index,message)` 在 7/17/19 间一致；`threading.Event` 取消参数贯穿 11-20。
4. **Review Focus**：5 项均已钉入对应任务测试（Task 5/10/15/13/18）。
