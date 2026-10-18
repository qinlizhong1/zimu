# 13 项改进逐项审查报告（Task 25）

状态四态：✅ 已实现且测试通过 / 🟡 已实现未充分验证（说明缺什么） /
❌ 未实现 / ⛔ 当前环境无法验证（说明原因与所需条件）。
依据均为真实测试名与实测数据（tests/reports/2026-10-18_report.json）。

| # | 改进点 | 状态 | 依据 |
|---|---|---|---|
| 1 | MMS 链路分层验证（§6.6 L1-L5） | ✅（L1-L4）/ ⛔（L5） | L1-L4: `test_mms_layers.py`（帧率推导交叉核对、token 全在词表、全链路时间对应）；L5 真实语音精度需真实素材，当前仅有 say 合成数据，报告 data_origin=synthetic 已明示不能证明真实精度 |
| 2 | 内存分流策略（实测公式替代分钟数） | ✅ | `test_ctc_wholefile.py::test_estimate_dp_memory_uses_measured_formula`、`test_decide_route_uses_memory_not_minutes`（states×min(8000,frames)×4B，实测记录 resources/mms_verification.md 误差<0.2MB）；anchored 路线实测 `test_long_audio_anchored_memory_bounded`（分段 61MB < 整段 129MB） |
| 3 | 锚点两段式细则（五维检查/首尾段/上下文重叠/重试上限） | ✅ | `test_ctc_anchors.py`：重复句拒绝 `test_anchor_repetition_rejected`、首尾覆盖 `test_first_last_segments_covered`、稀疏锚点不误杀、二分兜底内存有界；锚点丢弃原因写入 meta（实测 score -3.58 误配被拒） |
| 4 | 四层映射链（many_to_many/RemovedChar/禁下标反推/往返一致） | ✅ | `test_normalizer.py` 14 例（含往返一致性、Unicode 边界）、`test_romanizer.py`（unmappable、1:N、层内参照） |
| 5 | 分数与指标分离（RawScore 未校准/校准三态） | ✅ | models.RawScore 结构 + `test_config.py` calibration 三态 + 报告必填 calibration 字段（`test_report_writer.py` 强制） |
| 6 | 八状态机（重试记录/跨引擎合并/取消语义） | ✅ | `test_aligner_service.py` 8 例（重试≤2、CANCELLED 不启新阶段、跨引擎冲突双标 needs_review、双败 TASK_FAILED）+ `test_task_manager.py` 阶段状态落盘 |
| 7 | 时间轴/SRT/输出验证分级 + re-parse + 双阈值 | ✅ | `test_timeline_validator.py` 14 例（硬错误/警告分级）、`test_subtitle_writer.py`（re-parse 逐字段、毫秒舍入修复）、`test_video_renderer.py::test_verify_output_dual_threshold`（0.5s 过/3s 错） |
| 8 | 编辑/重导出/恢复（EditRecord/哈希恢复/清理策略） | ✅ | `test_editor_model.py`（EditRecord、original_text 不变、内存导出）、`test_task_manager.py` + `tests/faults/test_recovery.py`（三哈希匹配跳过、不匹配全重跑、产物丢失回退） |
| 细1 | 对齐失败与讲稿不匹配区分（四类分录） | 🟡 | `report_writer.four_category_anomalies` 四类分组 + 报告落盘已测（`test_report_writer.py`）；但引擎侧自动归集 script_unmatched/audio_extra 的证据链仅部分接线（whisper 引擎标 unmatched/suspected_asr_error），真实差异场景的分录质量未充分验证——需真实"讲稿与音频不一致"素材 |
| 细2 | 切分约束不凌驾时间戳 | ✅ | `test_segmenter.py::test_overwide_warning_keeps_timestamps`、`test_fast_speech_too_short_warning`（不拉长）；强制切分保总时长 `test_long_text_forced_split_with_warning` |
| 细3 | 烧录自检（六项含冒烟） | ✅（检测逻辑）/ ⛔（本机通过路径） | `check_env` 六项实现且有失败诊断断言（`test_check_env_items_and_guidance`）；本机 brew ffmpeg 实测无 libass（-filters 零匹配），冒烟通过路径（YAVG>40）在本机无法执行，错误传播已测 `test_burn_error_propagates_when_env_broken`。补齐需 `brew reinstall ffmpeg` |
| 细4 | 稳定性故障注入（13 场景） | ✅ | `tests/faults/test_faults.py` 13 场景全绿，每场景断言 ≥3/4 类（状态/错误信息/保留/清理）；另有恢复专项 2 例 |
| 细5 | 指标可复现定义（§14.4 全表） | ✅ | `test_quality.py` 指标定义逐项；`scripts/run_test_report.py` 实测产出（覆盖率 1.0/0.875/1.0、峰值 RSS 1.6-2.5GB、耗时 9-12s、MMS 保留率 0.667、备用成功率 1.0，禁止手改数值） |

## 环境限制汇总

1. **烧录链路（⛔）**：本机 ffmpeg 无 libass → 任务级 task_ok_rate=0.0 属环境事实；
   对齐/切分/SRT/报告全链路正常。补齐：`brew reinstall ffmpeg` 后重跑
   `test_burn_progress_and_output` 与 `scripts/run_test_report.py`。
2. **真实语音精度（⛔ L5）**：全部对齐精度证据来自 say 合成语音；
   首次真实使用时应人工抽查 cues 时间（编辑器支持校正，EditRecord 留痕）。
3. **digits_mixed 降级（🟡 观察项）**：数字混排样例 MMS 覆盖率 <0.9 触发降级
   （whisper 兜底 0.875 可用）。MMS 阈值 uncalibrated；真实数据积累后标定
   `quality_thresholds.mms` 可减少无谓降级。
