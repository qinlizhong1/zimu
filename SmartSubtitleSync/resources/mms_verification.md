# MMS 链路分层验证结论（P0 spike 实测）

日期：2026-10-18。全部结论来自本机实际运行（macOS arm64 / Python 3.12.13 / 依赖版本见 LICENSES.md）。

## 必答问题

| 问题 | 结论 |
|---|---|
| 选定 checkpoint | **MahmoudAshraf/mms-300m-1130-forced-aligner**。首选 `facebook/mms-cslr-common` 实测 401 RepositoryNotFoundError（不存在或受限），按计划降级到备选 |
| vocab 是否罗马字符集 | 是。词表仅 **31** 个 token：`a-z` + `'` + `<blank>/<pad>/</s>/<unk>`，纯 uroman 罗马字符空间 |
| fps 推导值 vs 实测值 | config 卷积步长积推导 = **50.0**；3s 静音实测 49.67；真实语音实测 49.91。一致（误差 <2%） |
| L3 六类文本可编码 | **全部通过**：中文/英文缩写/数字/单位/术语/中英混排 经 uroman 后全部可编码为合法 token（详见 verify_mms.py 输出） |
| CTC blank id | **0**（`config.pad_token_id`→`<blank>`）。注意 tokenizer 的 pad=1 是另一个 token，混用会导致对齐坍缩到起点（已实测复现并修复） |
| 帧时间对应 | `determine_utterance_segments` 返回值**已是秒**（由 index_duration=1/fps 换算），不得再除帧率（已实测复现并修复） |
| 任一层失败 → 引擎决策 | L1-L4 全部通过，**MMS 保留为默认主引擎**。L5 未验证（无真实素材），按诚实性原则标注 |

## L4 端到端验证（say 合成中文语音）

- 语音："大家好，今天介绍计算机缓存。"（Tingting，3.406s）
- 对齐结果：单句段落 **[0.01s, 3.25s]**，置信分 -0.686（未校准算法分数，非概率）
- 声明：合成 TTS 语音只证明管线正确，**不能证明真实中文语音对齐精度**（L5 需真实素材）

## ctc-segmentation 内存模型（源码核实 + 实测）

源码核实（安装包 ctc_segmentation.py）：
- DP 表为**窗口化**分配：`np.zeros([min(min_window_size=8000, frames), states], float32)` —— 不是 O(frames×states)
- 回溯仅存 per-char 窗口偏移 `offsets[states]` int64
- 库内部 `lpz.astype(np.float32)` 会复制整个 lp 到 RAM（对 vocab=31 的本模型可忽略）
- 支持的失败保护：回溯 IndexError 时窗口倍增重试至 max_window_size=100000

实测（合成 lp，vocab=31，RssSampler 20ms 采样峰值）：

| 时长 | states | frames | 估算表 MB | 实测峰值增量 MB | DP 耗时 |
|---|---|---|---|---|---|
| 1 min | 226 | 3,000 | 2.7 | ~0（低于采样分辨率） | 0.02s |
| 5 min | 1,122 | 15,000 | 35.9 | 35.9 | 0.09s |
| 15 min | 3,362 | 45,000 | 107.6 | 107.7 | 0.21s |
| 60 min | 13,442 | 180,000 | 430.1 | 430.2 | 0.89s |

**实测内存公式（替换设计文档 §6.3 的"未验证初值"）：**

```
DP 内存 ≈ states × min(8000, frames) × 4 字节
lp RAM 副本 = frames × 31 × 4 字节（≈22MB/小时，可忽略）
```

- 估算与实测误差 < 0.2MB，公式可信
- **60 分钟整段对齐仅需 ~430MB**：16GB 内存的 Mac 上整段对齐可覆盖约 4 小时音频
- 设计影响：spec 的资源感知分流（decide_route）按实测公式实现；锚点两段式保留为超预算/小内存机器的回退路径；memmap 保留（推理与对齐阶段解耦、任务恢复复用），尽管 vocab=31 使其内存收益有限

## 模型权重许可（已实读模型卡）

- `MahmoudAshraf/mms-300m-1130-forced-aligner` 模型卡 frontmatter 实测为 **`license: cc-by-nc-4.0`**，自述为 torchaudio MMS-300M 对齐 checkpoint 的 HF Transformers 转换版。**非商业限制成立**：本项目及使用者的输出用途需遵守 CC-BY-NC-4.0（README 已声明）。此结论来自下载模型卡原文阅读（hf_hub_download README.md），非二手资料。

## 供 Task 11/12 使用的机器可读配置

见 `resources/mms_config.json`：model_name / fps=50.0 / vocab_size=31 / dp_mem_formula / mem_measurements。
