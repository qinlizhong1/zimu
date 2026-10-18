# 依赖许可证清单（实测）

核实日期：2026-10-18。核实方式：以 `.venv` 内**实际安装包**的 dist-info METADATA / LICENSE 文件为准（非二手资料）。
上游仓库仅在本机元数据未声明时作补充参考，且注明"未在本机核实"。

## 实测版本（verify_env.py 输出）

```json
{
  "python": "3.12.13",
  "machine": "arm64",
  "numpy": "2.5.4",
  "psutil": "7.2.2",
  "torch": "2.14.1",
  "torchaudio": "2.11.0",
  "transformers": "5.20.1",
  "uroman": "1.3.1.1",
  "ctc_segmentation": "1.7.5",
  "faster_whisper": "1.2.1",
  "ctranslate2": "4.8.3",
  "torch_mps_available": "True",
  "PySide6": "6.12.0"
}
```

版本锁定见 `requirements.txt`（uv pip freeze 产物）。

## 许可证表

| 依赖 | 版本 | 许可证（本机证据） | 证据来源 | 结论 |
|---|---|---|---|---|
| torch | 2.14.1 | Apache-2.0 AND BSD-2/3-Clause AND MIT AND BSL-1.0（复合表达式） | dist-info METADATA `License-Expression` | 本地使用无限制 |
| torchaudio | 2.11.0 | **发行元数据未声明**；上游 github.com/pytorch/audio 自述 BSD 风格（未在本机核实） | METADATA 无 License 字段 | 与 torch 同源分发，本地使用风险低；如需分发再核实上游 |
| transformers | 5.20.1 | Apache 2.0 | dist-info METADATA `License` | 本地使用无限制 |
| uroman | 1.3.1.1 | Copyright (C) 2015-2020 Ulf Hermjakob, USC ISI | dist-info METADATA `License`（版权行） | PyPI 上游声明宽松许可；本地使用 |
| ctc-segmentation | 1.7.5 | **Apache-2.0** | dist-info `licenses/LICENSE` 文件全文 + 源码头 "Copyright 2020 TUM; Apache 2.0" | 本地使用无限制。设计文档曾推测 BSD，实测为 Apache-2.0，以本文件为准 |
| faster-whisper | 1.2.1 | MIT | dist-info METADATA `License` | 无限制（含 NOTICE） |
| ctranslate2 | 4.8.3 | MIT | dist-info METADATA `License` | 无限制。设计文档曾记 MPL-2.0，实测 METADATA 为 MIT，以本文件为准 |
| PySide6 | 6.12.0 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | dist-info METADATA `License` | **三选一许可**。本项目为本地个人桌面使用、不分发二进制，LGPL-3 动态链接即可；若未来闭源分发需 Qt 商业许可或 LGPL 合规（提供可重链接对象文件） |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | METADATA `License-Expression` | 无限制 |
| psutil | 7.2.2 | BSD-3-Clause | dist-info METADATA `License` | 无限制 |

## 模型权重许可（T3 实读模型卡核实）

| 模型 | 许可证 | 状态 |
|---|---|---|
| MahmoudAshraf/mms-300m-1130-forced-aligner（选定主引擎） | **cc-by-nc-4.0**（模型卡 frontmatter 实读，2026-10-18） | **已核实**。非商业限制成立：仅限非商业用途，README 已显著声明。首选 facebook/mms-cslr-common 实测 401 不可用，已弃 |
| faster-whisper 所用 Whisper 权重（openai/whisper 系） | MIT（OpenAI 模型卡自述，**未在本机核实**） | 首次下载时随 T14 核实并回填 |

## 结论

全部 Python 依赖在本机（macOS arm64 / Python 3.12.13）实测安装、导入成功，torch MPS 可用（本项目默认仍走 CPU 推理）。
唯一需要持续关注的许可项：MMS 权重的 NC 条款（T3 核实）与 PySide6 的 LGPL 分发义务（当前不分发，无影响）。
