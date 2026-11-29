# 工作台右卡片改版：讲稿对齐入口 → 多音字配置按钮（短设计）

日期：2026-11-24　状态：已确认（对话中批准）

## 意图与动机

用户维护 v2 TTS 发音纠正配置（`tts.pronunciation_map`，数百条多音字/术语映射）的方式是
手工打开 `video_translator/video_translator/config/default.yaml` 编辑（git status 早已体现）。
把工作台右卡片上无人使用的"打开讲稿对齐"按钮改为直接打开该文件，缩短这条手工路径。

## 事实依据（侦察结论）

- 多音字配置 = `tts.pronunciation_map`（default.yaml:19-），消费方是 EdgeTTSEngine
  合成前文本预处理（步骤②配音发音纠正来源）。
- 配置加载链（v2 `config/settings.py::from_yaml`）：default.yaml ←
  `~/.video_translator/config.yaml` ← `VIDEO_TRANSLATOR_*` env。本机用户级覆盖仅含
  DEEPSEEK_API_KEY，不碰 pronunciation_map，直接编辑 default.yaml 完全生效。
- 步骤①②经子进程调 v2 CLI，每次运行重新读配置：改完保存，下一次点步骤按钮即生效，
  GUI 无需重启。
- 打开文件机制现成：`WorkflowWindow._open_in_coteditor`（CotEditor 优先，未装退回系统
  默认应用），"视频字幕"按钮已在用。
- 现有测试不引用 btn_align/_open_align/讲稿对齐，无测试破坏面。

## 目标 / 非目标

- 目标：右卡片按钮改为打开 default.yaml（多音字配置），文案与卡片标题相应更新；
  移除 `_open_align`。
- 非目标：不改 v2 配置加载逻辑；不做配置编辑 GUI；不删除 MainWindow 及对齐模式代码
  （仅失去 GUI 入口，保留命令行/代码可达性）。

## 方案取舍

- 打开 default.yaml vs 打开 `~/.video_translator/config.yaml`：选前者——现有数百条映射
  就在 default.yaml 里，加条目要看得见全量、避免重复；用户级文件从空 map 起步看不到
  既有条目。风险（v2 subtree 未来合并可能与手改冲突）已存在，非本次引入。
- 打开方式：复用 `_open_in_coteditor`，与"视频字幕"一致。
- 对齐入口：直接砍掉 GUI 入口（用户确认没用过），代码保留。

## 实现要点

- `app/ui/workflow_window.py`：
  - 按钮改文案"多音字配置（发音纠正）"，点击 → 用 `_open_in_coteditor` 打开
    `Path(__file__).resolve().parents[2] / "video_translator/video_translator/config/default.yaml"`。
  - 右卡片标题/描述从"讲稿对齐"改为"任务工具"语义（汇总.txt/视频字幕/多音字配置同卡）。
  - 删 `_open_align` 及 `MainWindow` 引用（`self._align_win` 一并去除）。
- 测试：为按钮行为补一条单测（fake 掉 CotEditor 调用断言目标路径）。

## 遗留给实现者

- 卡片标题具体措辞、按钮文案微调，实现时可按排版微调。
